package server

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strconv"
	"strings"
	"testing"

	"github.com/yansircc/llm-broker/internal/auth"
	"github.com/yansircc/llm-broker/internal/domain"
	"github.com/yansircc/llm-broker/internal/driver"
	"github.com/yansircc/llm-broker/internal/relay"
)

func TestCompatCodexChatCompletions(t *testing.T) {
	const messages = `"messages":[
		{"role":"system","content":"Keep answers short."},
		{"role":"user","content":[{"type":"text","text":"Read the note"},{"type":"image_url","image_url":{"url":"https://example.com/note.png"}}]},
		{"role":"assistant","tool_calls":[{"id":"call_old","type":"function","function":{"name":"lookup","arguments":"{}"}}]},
		{"role":"tool","tool_call_id":"call_old","content":"previous result"}
	], "tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object"}}}],
	"tool_choice":{"type":"function","function":{"name":"lookup"}},
	"parallel_tool_calls":false,"temperature":0.5,"max_tokens":1024`
	const created = `{"type":"response.created","response":{"id":"resp_1","created_at":1700000000}}`
	const usage = `"usage":{"input_tokens":10,"output_tokens":3,"input_tokens_details":{"cached_tokens":5}}`
	for _, tc := range []struct {
		name, model string
		stream      bool
		events      []string
	}{
		{"json text", "gpt-6.2-sol", false, []string{
			`{"type":"response.output_text.delta","output_index":0,"delta":"O"}`,
			`{"type":"response.completed","response":{"output":[{"type":"message","content":[{"type":"output_text","text":"OK"}]}],` + usage + `}}`,
		}},
		{"json tool call", "codex/gpt-6.2-sol", false, []string{
			`{"type":"response.completed","response":{"output":[{"type":"function_call","call_id":"call_new","name":"lookup","arguments":"{}"}],` + usage + `}}`,
		}},
		{"stream tool call", "openai/gpt-6.2-sol", true, []string{
			`{"type":"response.output_item.added","output_index":1,"item":{"type":"function_call","call_id":"call_new","name":"lookup","arguments":""}}`,
			`{"type":"response.function_call_arguments.delta","output_index":1,"delta":"{"}`,
			`{"type":"response.function_call_arguments.delta","output_index":1,"delta":"}"}`,
			`{"type":"response.function_call_arguments.done","output_index":1,"arguments":"{}"}`,
			`{"type":"response.completed","response":{"output":[{"type":"reasoning"},{"type":"function_call","call_id":"call_new","name":"lookup","arguments":"{}"}],` + usage + `}}`,
		}},
		{"stream text", "codex/gpt-6.2-sol", true, []string{
			`{"type":"response.output_text.delta","output_index":0,"delta":"O"}`,
			`{"type":"response.output_text.delta","output_index":0,"delta":"K"}`,
			`{"type":"response.completed","response":{"output":[{"type":"message","content":[{"type":"output_text","text":"OK"}]}],` + usage + `}}`,
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			calls := 0
			handler := newCodexChatTestHandler(t, false, func(req *http.Request) (*http.Response, error) {
				calls++
				if req.URL.Path != "/backend-api/codex/responses" ||
					req.Header.Get("Authorization") != "Bearer test-token" ||
					req.Header.Get("Chatgpt-Account-Id") != "sub-codex" ||
					req.Header.Get("Accept") != "text/event-stream" {
					t.Fatalf("upstream request = %s, headers = %v", req.URL, req.Header)
				}
				raw, err := io.ReadAll(req.Body)
				if err != nil {
					t.Fatal(err)
				}
				for path, want := range map[string]any{
					"model": "gpt-6.2-sol", "stream": true, "store": false,
					"input.0.role": "developer", "input.0.content.0.text": "Keep answers short.", "input.1.content.1.type": "input_image",
					"input.2.call_id": "call_old", "input.3.call_id": "call_old", "input.3.output": "previous result",
					"tools.0.name": "lookup", "tool_choice.name": "lookup", "parallel_tool_calls": false,
				} {
					if got := codexCompatJSONPath(t, raw, path); got != want {
						t.Errorf("upstream %s = %v, want %v (body %s)", path, got, want, raw)
					}
				}
				reply := "data: " + strings.Join(append([]string{created}, tc.events...), "\r\n\r\ndata: ") + "\r\n\r\n"
				return codexCompatSSEResponse(reply), nil
			})

			body := fmt.Sprintf(`{"model":%q,"stream":%t,"stream_options":{"include_usage":true},%s}`, tc.model, tc.stream, messages)
			w := serveCodexCompat(handler, http.MethodPost, "/compat/v1/chat/completions", body, "compat-token")
			if w.Code != http.StatusOK || calls != 1 {
				t.Fatalf("status = %d, upstream calls = %d, body = %s", w.Code, calls, w.Body.String())
			}
			if !tc.stream {
				finishReason := "stop"
				if tc.name == "json tool call" {
					finishReason = "tool_calls"
					if got := codexCompatJSONPath(t, w.Body.Bytes(), "choices.0.message.tool_calls.0.id"); got != "call_new" {
						t.Errorf("tool call id = %v", got)
					}
					if got := codexCompatJSONPath(t, w.Body.Bytes(), "choices.0.message.content"); got != nil {
						t.Errorf("tool call content = %v, want null", got)
					}
				} else if got := codexCompatJSONPath(t, w.Body.Bytes(), "choices.0.message.content"); got != "OK" {
					t.Errorf("content = %v", got)
				}
				for path, want := range map[string]any{
					"object": "chat.completion", "id": "resp_1", "model": "codex/gpt-6.2-sol",
					"choices.0.finish_reason": finishReason, "usage.total_tokens": float64(13),
				} {
					if got := codexCompatJSONPath(t, w.Body.Bytes(), path); got != want {
						t.Errorf("response %s = %v, want %v", path, got, want)
					}
				}
				return
			}

			var gotText, gotArgs, gotCall, gotFinish string
			var gotUsage int
			for _, frame := range strings.Split(strings.TrimSuffix(w.Body.String(), "\n\n"), "\n\n") {
				body := strings.TrimPrefix(frame, "data: ")
				if body == "[DONE]" {
					continue
				}
				var chunk struct {
					Object  string `json:"object"`
					Choices []struct {
						Delta struct {
							Content   string `json:"content"`
							ToolCalls []struct {
								Index    int    `json:"index"`
								ID       string `json:"id"`
								Function struct {
									Arguments string `json:"arguments"`
								} `json:"function"`
							} `json:"tool_calls"`
						} `json:"delta"`
						Finish string `json:"finish_reason"`
					} `json:"choices"`
					Usage *compatOpenAIChatUsageInfo `json:"usage"`
				}
				if err := json.Unmarshal([]byte(body), &chunk); err != nil || chunk.Object != "chat.completion.chunk" {
					t.Fatalf("chunk = %s, err = %v", body, err)
				}
				if chunk.Usage != nil {
					gotUsage = chunk.Usage.TotalTokens
				}
				for _, choice := range chunk.Choices {
					gotText += choice.Delta.Content
					gotFinish += choice.Finish
					for _, call := range choice.Delta.ToolCalls {
						if call.Index != 0 {
							t.Errorf("tool index = %d, want 0", call.Index)
						}
						gotCall += call.ID
						gotArgs += call.Function.Arguments
					}
				}
			}
			if tc.name == "stream tool call" && (gotCall != "call_new" || gotArgs != "{}" || gotFinish != "tool_calls") {
				t.Errorf("tool call = %q %q (%s)", gotCall, gotArgs, gotFinish)
			}
			if tc.name == "stream text" && (gotText != "OK" || gotFinish != "stop") {
				t.Errorf("text = %q (%s)", gotText, gotFinish)
			}
			if gotUsage != 13 || !strings.HasSuffix(w.Body.String(), "data: [DONE]\n\n") {
				t.Errorf("stream usage or termination missing: %s", w.Body.String())
			}
		})
	}
}

func codexCompatJSONPath(t *testing.T, body []byte, path string) any {
	t.Helper()
	var value any
	if err := json.Unmarshal(body, &value); err != nil {
		t.Fatal(err)
	}
	for _, key := range strings.Split(path, ".") {
		switch node := value.(type) {
		case map[string]any:
			child, ok := node[key]
			if !ok {
				t.Fatalf("missing key %q in %q (body %s)", key, path, body)
			}
			value = child
		case []any:
			index, err := strconv.Atoi(key)
			if err != nil || index < 0 || index >= len(node) {
				t.Fatalf("invalid index %q in %q (body %s)", key, path, body)
			}
			value = node[index]
		default:
			t.Fatalf("cannot read %q at %q (body %s)", key, path, body)
		}
	}
	return value
}

func TestCompatCodexCatalogAndTruncatedResponse(t *testing.T) {
	handler := newCodexChatTestHandler(t, false, func(req *http.Request) (*http.Response, error) {
		return codexCompatSSEResponse("data: {\"type\":\"response.created\"}\n\n"), nil
	})
	w := serveCodexCompat(handler, http.MethodGet, "/compat/v1/models", "", "")
	if w.Code != http.StatusUnauthorized {
		t.Fatalf("anonymous model list status = %d", w.Code)
	}
	w = serveCodexCompat(handler, http.MethodGet, "/compat/v1/models", "", "compat-token")
	if w.Code != http.StatusOK || !strings.Contains(w.Body.String(), `"codex/gpt-6.2-sol"`) {
		t.Fatalf("model list status = %d, body = %s", w.Code, w.Body.String())
	}
	w = serveCodexCompat(handler, http.MethodPost, "/compat/v1/chat/completions", `{"model":"gpt-6.2-sol","messages":[{"role":"user","content":"hi"}]}`, "compat-token")
	if w.Code != http.StatusBadGateway || !strings.Contains(w.Body.String(), "ended before completion") {
		t.Fatalf("truncated upstream status = %d, body = %s", w.Code, w.Body.String())
	}
}

func TestNativeCodexChatCompletionsUsesDirectAccount(t *testing.T) {
	const path = "/openai/v1/chat/completions"
	const request = `{"model":"gpt-6.2-sol","messages":[{"role":"system","content":"Reply with OK."},{"role":"user","content":"hi"}]}`
	upstreamCalls := 0
	handler := newCodexChatTestHandler(t, true, func(req *http.Request) (*http.Response, error) {
		upstreamCalls++
		if req.URL.Path != "/backend-api/codex/responses" || req.Header.Get("Chatgpt-Account-Id") != "sub-codex" {
			t.Fatalf("unexpected Responses upstream %s for account %q", req.URL, req.Header.Get("Chatgpt-Account-Id"))
		}
		raw, err := io.ReadAll(req.Body)
		if err != nil {
			t.Fatal(err)
		}
		if got := codexCompatJSONPath(t, raw, "input.0.role"); got != "developer" {
			t.Errorf("first message role = %v, want developer", got)
		}
		return codexCompatSSEResponse(`data: {"type":"response.completed","response":{"id":"resp_native","output":[{"type":"message","content":[{"type":"output_text","text":"OK"}]}]}}` + "\n\n"), nil
	})
	for _, tc := range []struct {
		path, token, body string
		status            int
	}{
		{path, "compat-token", request, http.StatusForbidden},
		{path, "native-token", strings.Replace(request, "gpt-6.2-sol", "claude-sonnet-5-5", 1), http.StatusBadRequest},
		{"/compat/v1/chat/completions", "compat-token", request, http.StatusServiceUnavailable},
	} {
		w := serveCodexCompat(handler, http.MethodPost, tc.path, tc.body, tc.token)
		if w.Code != tc.status || upstreamCalls != 0 {
			t.Fatalf("%s status = %d, want %d, upstream calls = %d, body = %s", tc.path, w.Code, tc.status, upstreamCalls, w.Body.String())
		}
	}
	w := serveCodexCompat(handler, http.MethodPost, path, request, "native-token")
	if w.Code != http.StatusOK || upstreamCalls != 1 {
		t.Fatalf("native chat status = %d, upstream calls = %d, body = %s", w.Code, upstreamCalls, w.Body.String())
	}
	if got := codexCompatJSONPath(t, w.Body.Bytes(), "choices.0.message.content"); got != "OK" {
		t.Errorf("content = %v, want OK", got)
	}
	if got := codexCompatJSONPath(t, w.Body.Bytes(), "model"); got != "gpt-6.2-sol" {
		t.Errorf("model = %v, want gpt-6.2-sol", got)
	}
}

func newCodexChatTestHandler(t *testing.T, direct bool, upstream roundTripFunc) http.Handler {
	t.Helper()
	srv := newTestServer(t)
	ctx := context.Background()
	cellID := ""
	if !direct {
		cellID = "codex-cell"
		if err := srv.pool.SaveCell(&domain.EgressCell{
			ID: cellID, Name: "Codex", Status: domain.EgressCellActive,
			Proxy:  &domain.ProxyConfig{Type: "socks5", Host: "127.0.0.1", Port: 11080},
			Labels: map[string]string{"lane": "all"},
		}); err != nil {
			t.Fatal(err)
		}
	}
	if err := srv.pool.Add(&domain.Account{
		ID: "codex-account", Provider: domain.ProviderCodex, Subject: "sub-codex",
		Status: domain.StatusActive, Priority: 1, CellID: cellID,
	}); err != nil {
		t.Fatal(err)
	}
	for _, surface := range []domain.Surface{domain.SurfaceCompat, domain.SurfaceNative} {
		name := string(surface)
		if err := srv.store.CreateUser(ctx, &domain.User{
			ID: name + "-user", Name: name, Status: "active", TokenHash: tokenHash(name + "-token"),
			AllowedSurface: surface, BoundAccountID: "codex-account",
		}); err != nil {
			t.Fatal(err)
		}
	}
	drv := driver.NewCodexDriver(driver.CodexConfig{APIURL: "https://codex.example/backend-api/codex/responses"})
	srv.catalogDrivers = map[domain.Provider]driver.Descriptor{domain.ProviderCodex: drv}
	srv.authMw = auth.NewMiddleware("admin-token", srv.store)
	srv.relay = relay.New(srv.pool, staticTokenProvider{}, srv.store, relay.Config{MaxRequestBodyMB: 60},
		staticTransportProvider{client: &http.Client{Transport: upstream}}, srv.bus,
		map[domain.Provider]driver.ExecutionDriver{domain.ProviderCodex: drv})
	t.Cleanup(srv.relay.WaitForLogFlush)
	t.Cleanup(srv.WaitForLogFlush)
	mux := http.NewServeMux()
	srv.registerRelayRoutes(mux)
	return mux
}

func serveCodexCompat(handler http.Handler, method, path, body, token string) *httptest.ResponseRecorder {
	req := httptest.NewRequest(method, path, strings.NewReader(body))
	if token != "" {
		req.Header.Set("Authorization", "Bearer "+token)
	}
	w := httptest.NewRecorder()
	handler.ServeHTTP(w, req)
	return w
}

func codexCompatSSEResponse(body string) *http.Response {
	return &http.Response{
		StatusCode: http.StatusOK,
		Header:     http.Header{"Content-Type": {"text/event-stream"}},
		Body:       io.NopCloser(strings.NewReader(body)),
	}
}
