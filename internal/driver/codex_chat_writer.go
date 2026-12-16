package driver

import (
	"bytes"
	"cmp"
	"encoding/json"
	"net/http"
	"slices"
	"strings"
	"time"
)

type codexChatContentPart struct {
	Type    string `json:"type"`
	Text    string `json:"text"`
	Refusal string `json:"refusal"`
}

type codexChatResponseItem struct {
	Type      string                 `json:"type"`
	Content   []codexChatContentPart `json:"content"`
	CallID    string                 `json:"call_id"`
	Name      string                 `json:"name"`
	Arguments string                 `json:"arguments"`
}

type codexChatResponse struct {
	ID         string                  `json:"id"`
	Created    int64                   `json:"created_at"`
	Output     []codexChatResponseItem `json:"output"`
	Incomplete struct {
		Reason string `json:"reason"`
	} `json:"incomplete_details"`
	Error *codexChatError `json:"error"`
	Usage *struct {
		Input       int             `json:"input_tokens"`
		Output      int             `json:"output_tokens"`
		InputExtra  json.RawMessage `json:"input_tokens_details"`
		OutputExtra json.RawMessage `json:"output_tokens_details"`
	} `json:"usage"`
}

type codexChatEvent struct {
	Type         string                `json:"type"`
	OutputIndex  int                   `json:"output_index"`
	ContentIndex int                   `json:"content_index"`
	Delta        string                `json:"delta"`
	Arguments    string                `json:"arguments"`
	Item         codexChatResponseItem `json:"item"`
	Response     codexChatResponse     `json:"response"`
	Error        *codexChatError       `json:"error"`
	Message      string                `json:"message"`
}

type codexChatError struct {
	Message string `json:"message"`
	Type    string `json:"type"`
}

type codexChatOutputPart struct {
	refusal bool
	text    strings.Builder
}

type codexChatPartIndex struct {
	output  int
	content int
}

type codexChatOutputTool struct {
	call codexChatToolCall
	args strings.Builder
}

type codexChatUsage struct {
	PromptTokens            int             `json:"prompt_tokens"`
	CompletionTokens        int             `json:"completion_tokens"`
	TotalTokens             int             `json:"total_tokens"`
	PromptTokensDetails     json.RawMessage `json:"prompt_tokens_details,omitempty"`
	CompletionTokensDetails json.RawMessage `json:"completion_tokens_details,omitempty"`
}

type codexChatDelta struct {
	Role      string              `json:"role,omitempty"`
	Content   string              `json:"content,omitempty"`
	Refusal   string              `json:"refusal,omitempty"`
	ToolCalls []codexChatToolCall `json:"tool_calls,omitempty"`
}

type codexChatStreamChoice struct {
	Index        int            `json:"index"`
	Delta        codexChatDelta `json:"delta"`
	FinishReason *string        `json:"finish_reason"`
}

// CodexChatWriter projects the Codex Responses SSE stream onto a Chat
// Completions stream or one JSON completion.
type CodexChatWriter struct {
	dst          http.ResponseWriter
	header       http.Header
	status       int
	stream       bool
	includeUsage bool
	model        string
	id           string
	created      int64

	lines       bytes.Buffer
	data        [][]byte
	rawError    bytes.Buffer
	started     bool
	terminal    bool
	complete    bool
	failed      bool
	writeErr    error
	parts       map[codexChatPartIndex]*codexChatOutputPart
	toolIndexes map[int]int
	tools       []*codexChatOutputTool
}

func NewCodexChatWriter(dst http.ResponseWriter, model string, stream, includeUsage bool) *CodexChatWriter {
	return &CodexChatWriter{
		dst: dst, header: make(http.Header), model: model, stream: stream, id: "chatcmpl-compat",
		includeUsage: includeUsage, created: time.Now().Unix(),
		parts: make(map[codexChatPartIndex]*codexChatOutputPart), toolIndexes: make(map[int]int),
	}
}

func (w *CodexChatWriter) Header() http.Header { return w.header }

func (w *CodexChatWriter) WriteHeader(status int) {
	if w.status == 0 {
		w.status = status
	}
}

func (w *CodexChatWriter) Write(p []byte) (int, error) {
	if w.writeErr != nil {
		return 0, w.writeErr
	}
	w.WriteHeader(http.StatusOK)
	if w.status != http.StatusOK {
		return w.rawError.Write(p)
	}

	w.lines.Write(p)
	for !w.terminal && !w.failed && w.writeErr == nil {
		line, _, ok := bytes.Cut(w.lines.Bytes(), []byte("\n"))
		if !ok {
			break
		}
		w.consumeLine(line)
		w.lines.Next(len(line) + 1)
	}
	if w.terminal || w.failed {
		w.lines.Reset()
	}
	return len(p), w.writeErr
}

func (w *CodexChatWriter) Flush() {
	// Codex flushes every upstream event. Only flush once the client has
	// received a Chat Completions chunk or an SSE error.
	if w.started && w.stream {
		if flusher, ok := w.dst.(http.Flusher); ok {
			flusher.Flush()
		}
	}
}

func (w *CodexChatWriter) consumeLine(line []byte) {
	line = bytes.TrimSuffix(line, []byte("\r"))
	if payload, ok := bytes.CutPrefix(line, []byte("data:")); ok {
		w.data = append(w.data, bytes.Clone(bytes.TrimPrefix(payload, []byte(" "))))
		return
	}
	if len(line) != 0 || len(w.data) == 0 {
		return
	}
	payload := bytes.Join(w.data, []byte("\n"))
	w.data = nil
	if bytes.Equal(bytes.TrimSpace(payload), []byte("[DONE]")) {
		return
	}
	var event codexChatEvent
	if err := json.Unmarshal(payload, &event); err != nil {
		w.fail(http.StatusBadGateway, "invalid Codex Responses event")
		return
	}
	w.handleEvent(event)
}

func (w *CodexChatWriter) handleEvent(event codexChatEvent) {
	if response := event.Response; !w.started {
		if response.ID != "" {
			w.id = response.ID
		}
		if response.Created != 0 {
			w.created = response.Created
		}
	}
	switch event.Type {
	case "response.output_text.delta", "response.refusal.delta":
		w.appendText(codexChatPartIndex{event.OutputIndex, event.ContentIndex}, event.Type == "response.refusal.delta", event.Delta)
	case "response.output_item.added", "response.output_item.done":
		w.acceptItem(event.OutputIndex, event.Item)
	case "response.function_call_arguments.delta":
		if index, ok := w.toolIndexes[event.OutputIndex]; ok {
			w.appendArguments(index, event.Delta)
		}
	case "response.function_call_arguments.done":
		if index, ok := w.toolIndexes[event.OutputIndex]; ok {
			w.acceptArguments(index, event.Arguments)
		}
	case "response.completed", "response.incomplete":
		for i, item := range event.Response.Output {
			w.acceptItem(i, item)
		}
		var usage *codexChatUsage
		if u := event.Response.Usage; u != nil {
			usage = &codexChatUsage{
				PromptTokens: u.Input, CompletionTokens: u.Output, TotalTokens: u.Input + u.Output,
				PromptTokensDetails: u.InputExtra, CompletionTokensDetails: u.OutputExtra,
			}
		}
		w.finish(event, usage)
	case "response.failed", "error":
		message := event.Message
		if event.Response.Error != nil {
			message = event.Response.Error.Message
		} else if event.Error != nil {
			message = event.Error.Message
		}
		w.fail(http.StatusBadGateway, message)
	}
}

func (w *CodexChatWriter) acceptItem(outputIndex int, item codexChatResponseItem) {
	switch item.Type {
	case "function_call":
		index, exists := w.toolIndexes[outputIndex]
		if !exists {
			if item.CallID == "" || item.Name == "" {
				return
			}
			index = len(w.tools)
			w.toolIndexes[outputIndex] = index
			call := codexChatToolCall{ID: item.CallID, Type: "function", Function: codexChatFunction{Name: item.Name}}
			w.tools = append(w.tools, &codexChatOutputTool{call: call})
			call.Index = &index
			w.emitDelta(codexChatDelta{ToolCalls: []codexChatToolCall{call}}, nil)
		}
		w.acceptArguments(index, item.Arguments)

	case "message":
		for i, part := range item.Content {
			key := codexChatPartIndex{outputIndex, i}
			text := part.Text
			if part.Type == "refusal" {
				text = part.Refusal
			} else if part.Type != "output_text" {
				continue
			}
			if existing := w.parts[key]; existing != nil {
				var ok bool
				text, ok = strings.CutPrefix(text, existing.text.String())
				if !ok {
					continue
				}
			}
			w.appendText(key, part.Type == "refusal", text)
		}
	}
}

func (w *CodexChatWriter) appendText(key codexChatPartIndex, refusal bool, text string) {
	if text == "" {
		return
	}
	part := w.parts[key]
	if part == nil {
		part = &codexChatOutputPart{refusal: refusal}
		w.parts[key] = part
	}
	part.text.WriteString(text)
	if refusal {
		w.emitDelta(codexChatDelta{Refusal: text}, nil)
	} else {
		w.emitDelta(codexChatDelta{Content: text}, nil)
	}
}

func (w *CodexChatWriter) acceptArguments(index int, arguments string) {
	if suffix, ok := strings.CutPrefix(arguments, w.tools[index].args.String()); ok {
		w.appendArguments(index, suffix)
	}
}

func (w *CodexChatWriter) appendArguments(index int, delta string) {
	if delta == "" {
		return
	}
	w.tools[index].args.WriteString(delta)
	w.emitDelta(codexChatDelta{
		ToolCalls: []codexChatToolCall{{Index: &index, Function: codexChatFunction{Arguments: delta}}},
	}, nil)
}

func (w *CodexChatWriter) finish(event codexChatEvent, usage *codexChatUsage) {
	w.terminal = true
	reason := "stop"
	if event.Type == "response.incomplete" {
		reason = "length"
		if event.Response.Incomplete.Reason == "content_filter" {
			reason = "content_filter"
		}
	} else if len(w.tools) > 0 {
		reason = "tool_calls"
	}
	if w.stream {
		w.emitDelta(codexChatDelta{}, &reason)
		if w.includeUsage && usage != nil {
			w.emitChunk([]codexChatStreamChoice{}, usage)
		}
		w.write([]byte("data: [DONE]\n\n"))
		w.Flush()
	} else {
		w.writeCompletion(reason, usage)
	}
	w.complete = w.writeErr == nil
}

func (w *CodexChatWriter) writeCompletion(reason string, usage *codexChatUsage) {
	keys := make([]codexChatPartIndex, 0, len(w.parts))
	for key := range w.parts {
		keys = append(keys, key)
	}
	slices.SortFunc(keys, func(a, b codexChatPartIndex) int {
		if a.output != b.output {
			return cmp.Compare(a.output, b.output)
		}
		return cmp.Compare(a.content, b.content)
	})
	message := struct {
		Role      string              `json:"role"`
		Content   *string             `json:"content"`
		Refusal   string              `json:"refusal,omitempty"`
		ToolCalls []codexChatToolCall `json:"tool_calls,omitempty"`
	}{Role: "assistant"}
	for _, tool := range w.tools {
		call := tool.call
		call.Function.Arguments = tool.args.String()
		message.ToolCalls = append(message.ToolCalls, call)
	}
	var text, refusal strings.Builder
	for _, key := range keys {
		part := w.parts[key]
		if part.refusal {
			refusal.WriteString(part.text.String())
		} else {
			text.WriteString(part.text.String())
		}
	}
	if text.Len() > 0 || (len(w.tools) == 0 && refusal.Len() == 0) {
		content := text.String()
		message.Content = &content
	}
	message.Refusal = refusal.String()
	body := map[string]any{
		"id": w.id, "object": "chat.completion", "created": w.created, "model": w.model,
		"choices": []any{map[string]any{"index": 0, "message": message, "finish_reason": reason}},
	}
	if usage != nil {
		body["usage"] = usage
	}
	w.writeJSON(http.StatusOK, body)
}

func (w *CodexChatWriter) emitDelta(delta codexChatDelta, reason *string) {
	if !w.stream {
		return
	}
	if !w.started {
		w.dst.Header().Set("Content-Type", "text/event-stream")
		w.dst.Header().Set("Cache-Control", "no-cache")
		w.dst.WriteHeader(http.StatusOK)
		w.started = true
		w.emitChunk([]codexChatStreamChoice{{Delta: codexChatDelta{Role: "assistant"}}}, nil)
	}
	w.emitChunk([]codexChatStreamChoice{{Delta: delta, FinishReason: reason}}, nil)
}

func (w *CodexChatWriter) emitChunk(choices []codexChatStreamChoice, usage *codexChatUsage) {
	chunk := map[string]any{
		"id": w.id, "object": "chat.completion.chunk", "created": w.created, "model": w.model, "choices": choices,
	}
	if w.includeUsage {
		chunk["usage"] = usage
	}
	w.writeEvent(chunk)
}

func (w *CodexChatWriter) writeEvent(payload any) {
	data, err := json.Marshal(payload)
	if err != nil {
		w.writeErr = err
		return
	}
	w.write(append(append([]byte("data: "), data...), '\n', '\n'))
	w.Flush()
}

func (w *CodexChatWriter) writeJSON(status int, payload any) {
	w.dst.Header().Set("Content-Type", "application/json")
	w.dst.WriteHeader(status)
	w.started = true
	w.writeErr = json.NewEncoder(w.dst).Encode(payload)
}

func (w *CodexChatWriter) write(p []byte) {
	if w.writeErr == nil {
		_, w.writeErr = w.dst.Write(p)
	}
}

func (w *CodexChatWriter) fail(status int, message string) {
	w.failed = true
	if message == "" {
		message = "Codex Responses request failed"
	}
	payload := map[string]any{"error": codexChatError{Type: "server_error", Message: message}}
	if w.started && w.stream {
		w.writeEvent(payload)
	} else {
		w.writeJSON(status, payload)
	}
}

func (w *CodexChatWriter) Finalize() {
	if w.terminal || w.failed || w.writeErr != nil {
		return
	}
	if w.status != 0 && w.status != http.StatusOK {
		w.fail(w.status, extractCodexErrorMessage(w.rawError.Bytes()))
		return
	}
	if w.lines.Len() != 0 {
		w.consumeLine(w.lines.Bytes())
	}
	w.consumeLine(nil)
	if !w.terminal && !w.failed {
		w.fail(http.StatusBadGateway, "Codex Responses stream ended before completion")
	}
}

func (w *CodexChatWriter) Completed() bool { return w.complete }

func (w *CodexChatWriter) ClientResponseObservation() map[string]any {
	return map[string]any{
		"headers_written":      w.started,
		"terminal_signal_seen": w.terminal,
		"delivery_completed":   w.complete,
	}
}

var _ http.Flusher = (*CodexChatWriter)(nil)
