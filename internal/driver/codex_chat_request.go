package driver

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"
)

type codexChatRequest struct {
	Messages          []codexChatMessage `json:"messages"`
	Tools             []codexChatTool    `json:"tools"`
	ToolChoice        json.RawMessage    `json:"tool_choice"`
	ParallelToolCalls *bool              `json:"parallel_tool_calls"`
	ReasoningEffort   string             `json:"reasoning_effort"`
	ResponseFormat    json.RawMessage    `json:"response_format"`
	N                 *int               `json:"n"`
	StreamOptions     struct {
		IncludeUsage bool `json:"include_usage"`
	} `json:"stream_options"`
}

type codexChatMessage struct {
	Role       string              `json:"role"`
	Content    json.RawMessage     `json:"content"`
	Refusal    string              `json:"refusal"`
	ToolCalls  []codexChatToolCall `json:"tool_calls"`
	ToolCallID string              `json:"tool_call_id"`
}

type codexChatToolCall struct {
	Index    *int              `json:"index,omitempty"`
	ID       string            `json:"id,omitempty"`
	Type     string            `json:"type,omitempty"`
	Function codexChatFunction `json:"function"`
}

type codexChatFunction struct {
	Name      string `json:"name,omitempty"`
	Arguments string `json:"arguments"`
}

type codexChatTool struct {
	Type     string                     `json:"type"`
	Function map[string]json.RawMessage `json:"function"`
}

// IsCodexChatModel recognizes bare Codex model names using the driver catalog.
func IsCodexChatModel(model string) bool {
	_, known := codexModelEntryForID(model)
	return known
}

// TranslateCodexChatRequest converts Chat Completions history into stateless
// Responses input. The ChatGPT Codex endpoint delivers both response modes as SSE.
func TranslateCodexChatRequest(model string, raw []byte) ([]byte, bool, error) {
	var req codexChatRequest
	if err := json.Unmarshal(raw, &req); err != nil {
		return nil, false, fmt.Errorf("invalid Chat Completions request: %w", err)
	}
	if len(req.Messages) == 0 {
		return nil, false, fmt.Errorf("messages is required")
	}
	if req.N != nil && *req.N != 1 {
		return nil, false, fmt.Errorf("Codex supports one choice per request (n = 1)")
	}

	var input []map[string]any
	for i, msg := range req.Messages {
		items, err := codexChatInput(msg)
		if err != nil {
			return nil, false, fmt.Errorf("messages[%d]: %w", i, err)
		}
		input = append(input, items...)
	}

	tools := make([]map[string]json.RawMessage, 0, len(req.Tools))
	for _, tool := range req.Tools {
		var name string
		if tool.Type != "function" || json.Unmarshal(tool.Function["name"], &name) != nil || name == "" {
			return nil, false, fmt.Errorf("tools must contain named functions")
		}
		tool.Function["type"] = json.RawMessage(`"function"`)
		// Chat Completions defaults to non-strict functions. Keep that default
		// when the Responses endpoint would otherwise normalize the schema.
		if !codexChatHasValue(tool.Function["strict"]) {
			tool.Function["strict"] = json.RawMessage("false")
		}
		tools = append(tools, tool.Function)
	}

	choice, err := codexChatToolChoice(req.ToolChoice)
	if err != nil {
		return nil, false, err
	}
	body := map[string]any{
		"model":               model,
		"instructions":        "You are a helpful assistant.",
		"input":               input,
		"stream":              true,
		"store":               false,
		"tools":               tools,
		"tool_choice":         choice,
		"parallel_tool_calls": req.ParallelToolCalls == nil || *req.ParallelToolCalls,
	}
	// The ChatGPT Codex endpoint accepts reasoning and text controls. Chat
	// sampling parameters and output-token limits have no equivalent there.
	if effort := strings.TrimSpace(req.ReasoningEffort); effort != "" {
		body["reasoning"] = map[string]string{"effort": effort}
	}
	if codexChatHasValue(req.ResponseFormat) {
		format, err := codexChatTextFormat(req.ResponseFormat)
		if err != nil {
			return nil, false, err
		}
		body["text"] = map[string]any{"format": format}
	}
	encoded, err := json.Marshal(body)
	return encoded, req.StreamOptions.IncludeUsage, err
}

func codexChatInput(msg codexChatMessage) ([]map[string]any, error) {
	var items []map[string]any
	switch msg.Role {
	case "tool":
		var output string
		if msg.ToolCallID == "" || !codexChatHasValue(msg.Content) {
			return nil, fmt.Errorf("tool messages require tool_call_id and content")
		}
		if json.Unmarshal(msg.Content, &output) == nil {
			return []map[string]any{{"type": "function_call_output", "call_id": msg.ToolCallID, "output": output}}, nil
		}
		parts, err := codexChatContent(msg.Content, "input_text", false)
		if err != nil {
			return nil, err
		}
		return []map[string]any{{"type": "function_call_output", "call_id": msg.ToolCallID, "output": parts}}, nil

	case "system", "developer", "user", "assistant":
		role := msg.Role
		if role == "system" {
			// ChatGPT Codex accepts developer instructions in conversation history.
			role = "developer"
		}
		textType := "input_text"
		if msg.Role == "assistant" {
			textType = "output_text"
		}
		var content []map[string]any
		if codexChatHasValue(msg.Content) {
			var err error
			content, err = codexChatContent(msg.Content, textType, msg.Role == "user")
			if err != nil {
				return nil, err
			}
		}
		if msg.Role == "assistant" && msg.Refusal != "" {
			content = append(content, map[string]any{"type": "refusal", "refusal": msg.Refusal})
		}
		if len(content) > 0 {
			items = append(items, map[string]any{"type": "message", "role": role, "content": content})
		}
	default:
		return nil, fmt.Errorf("unsupported message role %q", msg.Role)
	}
	for _, call := range msg.ToolCalls {
		if msg.Role != "assistant" || call.Type != "function" || call.ID == "" || call.Function.Name == "" {
			return nil, fmt.Errorf("tool_calls must contain assistant function calls with an id and name")
		}
		items = append(items, map[string]any{
			"type": "function_call", "call_id": call.ID,
			"name": call.Function.Name, "arguments": call.Function.Arguments,
		})
	}
	if len(items) == 0 {
		return nil, fmt.Errorf("message requires content or tool_calls")
	}
	return items, nil
}

func codexChatContent(raw json.RawMessage, textType string, allowImages bool) ([]map[string]any, error) {
	var text string
	if json.Unmarshal(raw, &text) == nil {
		return []map[string]any{{"type": textType, "text": text}}, nil
	}
	var parts []struct {
		Type     string `json:"type"`
		Text     string `json:"text"`
		Refusal  string `json:"refusal"`
		ImageURL struct {
			URL    string `json:"url"`
			Detail string `json:"detail"`
		} `json:"image_url"`
	}
	if err := json.Unmarshal(raw, &parts); err != nil {
		return nil, fmt.Errorf("message content must be a string or an array of content parts")
	}
	content := make([]map[string]any, 0, len(parts))
	for _, part := range parts {
		switch {
		case part.Type == "text":
			content = append(content, map[string]any{"type": textType, "text": part.Text})
		case part.Type == "image_url" && allowImages && part.ImageURL.URL != "":
			detail := part.ImageURL.Detail
			if detail == "" {
				detail = "auto"
			}
			content = append(content, map[string]any{"type": "input_image", "image_url": part.ImageURL.URL, "detail": detail})
		case part.Type == "refusal" && textType == "output_text":
			content = append(content, map[string]any{"type": "refusal", "refusal": part.Refusal})
		default:
			return nil, fmt.Errorf("unsupported message content part %q", part.Type)
		}
	}
	return content, nil
}

func codexChatToolChoice(raw json.RawMessage) (any, error) {
	if !codexChatHasValue(raw) {
		return "auto", nil
	}
	var choice string
	if json.Unmarshal(raw, &choice) == nil {
		switch choice {
		case "auto", "none", "required":
			return choice, nil
		}
	}
	var function struct {
		Type     string `json:"type"`
		Function struct {
			Name string `json:"name"`
		} `json:"function"`
	}
	if json.Unmarshal(raw, &function) == nil && function.Type == "function" && function.Function.Name != "" {
		return map[string]string{"type": "function", "name": function.Function.Name}, nil
	}
	return nil, fmt.Errorf("tool_choice must be auto, none, required, or a named function")
}

func codexChatTextFormat(raw json.RawMessage) (map[string]json.RawMessage, error) {
	var format struct {
		Type       string                     `json:"type"`
		JSONSchema map[string]json.RawMessage `json:"json_schema"`
	}
	if err := json.Unmarshal(raw, &format); err != nil {
		return nil, fmt.Errorf("response_format must be an object")
	}
	switch format.Type {
	case "text", "json_object":
		return map[string]json.RawMessage{"type": json.RawMessage(fmt.Sprintf("%q", format.Type))}, nil
	case "json_schema":
		if !codexChatHasValue(format.JSONSchema["name"]) || !codexChatHasValue(format.JSONSchema["schema"]) {
			return nil, fmt.Errorf("response_format json_schema requires a name and schema")
		}
		format.JSONSchema["type"] = json.RawMessage(`"json_schema"`)
		return format.JSONSchema, nil
	default:
		return nil, fmt.Errorf("unsupported response_format type %q", format.Type)
	}
}

func codexChatHasValue(raw json.RawMessage) bool {
	trimmed := bytes.TrimSpace(raw)
	return len(trimmed) > 0 && !bytes.Equal(trimmed, []byte("null"))
}
