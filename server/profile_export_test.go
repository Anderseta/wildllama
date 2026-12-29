package server

import (
	"net/http"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/parser"
	"github.com/stretchr/testify/require"
)

func TestShowRecreateKeepsSplitWeightsAndMessageData(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	var s Server
	_, proj := createBinFile(t, map[string]any{"general.architecture": "clip", "general.type": "mmproj"}, nil)
	args := api.NewToolCallFunctionArguments()
	args.Set("city", "São Paulo")
	messages := []api.Message{
		{Role: "user", Content: "look", Images: []api.ImageData{{1, 2, 3}}},
		{Role: "assistant", Thinking: "choose tool", ToolCalls: []api.ToolCall{{ID: "call-1", Function: api.ToolCallFunction{Name: "weather", Arguments: args}}}},
		{Role: "tool", ToolName: "weather", ToolCallID: "call-1", Content: "sunny"},
	}
	req := api.CreateRequest{
		Model: "profile-sharded", Stream: &stream, License: "original",
		Files: map[string]string{
			"model-00001-of-00002.gguf": createSplitGGUFShard(t, 0, 2, 2, "blk.0.attn_q.weight"),
			"model-00002-of-00002.gguf": createSplitGGUFShard(t, 1, 2, 2, "blk.1.attn_q.weight"),
			"proj.gguf":                 proj,
		},
		DraftFiles: map[string]string{
			"draft-00001-of-00002.gguf": createSplitGGUFShard(t, 0, 2, 2, "draft.0.weight"),
			"draft-00002-of-00002.gguf": createSplitGGUFShard(t, 1, 2, 2, "draft.1.weight"),
		},
		Messages: messages,
	}
	w := createRequest(t, s.CreateHandler, req)
	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	before, err := GetModel(req.Model)
	require.NoError(t, err)
	shown, err := GetModelInfo(api.ShowRequest{Model: req.Model})
	require.NoError(t, err)
	require.Equal(t, messages, shown.Messages)
	require.Contains(t, shown.Modelfile, "FROM profile-sharded:latest\n")
	require.NotContains(t, shown.Modelfile, "sha256-")
	mf, err := parser.ParseFile(strings.NewReader(shown.Modelfile))
	require.NoError(t, err)
	derived, err := mf.CreateRequest(t.TempDir())
	require.NoError(t, err)
	derived.Model, derived.Stream = "profile-copy", &stream
	w = createRequest(t, s.CreateHandler, derived)
	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	after, err := GetModel(derived.Model)
	require.NoError(t, err)
	require.Equal(t, before.modelPaths(), after.modelPaths())
	require.Equal(t, before.ProjectorPaths, after.ProjectorPaths)
	require.Equal(t, before.DraftPath, after.DraftPath)
	require.Equal(t, before.DraftShardPaths, after.DraftShardPaths)
	require.Equal(t, before.Messages, after.Messages)
	require.Equal(t, before.License, after.License)
	require.Equal(t, before.HasGoTemplate, after.HasGoTemplate)
}

func TestShowRecreateKeepsMultilineDelimiters(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	var s Server
	_, digest := createBinFile(t, nil, nil)
	for _, value := range []string{"Example:\ndef f():\n    \"\"\"\n    Hello\n    \"\"\"\n", "A\"\"\"   \r\nB"} {
		req := api.CreateRequest{
			Model: "with-quotes", Files: map[string]string{"model.gguf": digest}, Stream: &stream,
			License: value, Template: value + "{{ .Prompt }}", System: value,
			Messages:   []api.Message{{Role: "user", Content: value}, {Role: "assistant", Content: "stored"}},
			Parameters: map[string]any{"stop": []string{"one", value, "two"}, "num_ctx": 2048},
		}
		res := createRequest(t, s.CreateHandler, req)
		require.Equal(t, http.StatusOK, res.Code, res.Body.String())
		shown, err := GetModelInfo(api.ShowRequest{Model: req.Model})
		require.NoError(t, err)
		mf, err := parser.ParseFile(strings.NewReader(shown.Modelfile))
		require.NoError(t, err)
		next, err := mf.CreateRequest(t.TempDir())
		require.NoError(t, err)
		require.Equal(t, int64(2048), next.Parameters["num_ctx"])
		next.Model, next.Stream = "copy-quotes", &stream
		res = createRequest(t, s.CreateHandler, next)
		require.Equal(t, http.StatusOK, res.Code, res.Body.String())
		after, err := GetModelInfo(api.ShowRequest{Model: next.Model})
		require.NoError(t, err)
		require.Equal(t, shown.ModelOptions, after.ModelOptions)
		require.Equal(t, req.System, after.System)
		require.Equal(t, req.Messages, after.Messages)
		require.Equal(t, req.Template, after.Template)
		require.Equal(t, req.License, after.License)
	}
}

func TestShowExportKeepsImplicitAndExplicitTemplatesDistinct(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	var s Server
	_, digest := createBinFile(t, nil, nil)
	for _, tc := range []struct{ name, template string }{
		{"raw", ""}, {"explicit", "{{ .Prompt }}"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			req := api.CreateRequest{Model: tc.name, Files: map[string]string{"model.gguf": digest}, Template: tc.template, Stream: &stream}
			res := createRequest(t, s.CreateHandler, req)
			require.Equal(t, http.StatusOK, res.Code, res.Body.String())
			info, err := GetModelInfo(api.ShowRequest{Model: tc.name})
			require.NoError(t, err)
			mf, err := parser.ParseFile(strings.NewReader(info.Modelfile))
			require.NoError(t, err)
			derived, err := mf.CreateRequest(t.TempDir())
			require.NoError(t, err)
			require.Equal(t, tc.template, derived.Template)
		})
	}
}

func TestShowExportParameterRoundTrip(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	env := map[string]string{"LLAMA_ARG_FLASH_ATTN": "on", "WILDLLAMA_MOE_ROUTE_LAYERS": "0,1"}
	for _, c := range []struct {
		name  string
		value any
		want  any
	}{
		{"runner_env", env, env},
		{"seed", float64(123456789), int64(123456789)},
		{"stop", []string{"one", "two"}, []string{"one", "two"}},
		{"stop", []any{"\"quoted\"", "\"", " leading", "\ttrailing\t"}, []string{"\"quoted\"", "\"", " leading", "\ttrailing\t"}},
	} {
		t.Run(c.name, func(t *testing.T) {
			m := Model{ModelPath: "mybase", Options: map[string]any{c.name: c.value}}
			m.Config.Requires = "0.22.0"
			mf, err := parser.ParseFile(strings.NewReader(m.String()))
			require.NoError(t, err)
			req, err := mf.CreateRequest(t.TempDir())
			require.NoError(t, err)
			require.Equal(t, c.want, req.Parameters[c.name])
			require.Equal(t, m.Config.Requires, req.Requires)
		})
	}
}

func TestCreateInheritedRemoteCannotAcceptDraft(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	var s Server
	base := api.CreateRequest{Model: "remote-base", From: "bob", RemoteHost: "https://ollama.com", Stream: &stream}
	w := createRequest(t, s.CreateHandler, base)
	require.Equal(t, http.StatusOK, w.Code, w.Body.String())
	_, digest := createBinFile(t, nil, nil)
	w = createRequest(t, s.CreateHandler, api.CreateRequest{Model: "remote-child", From: base.Model, DraftFiles: map[string]string{"draft.gguf": digest}, Stream: &stream})
	require.Equal(t, http.StatusBadRequest, w.Code, w.Body.String())
	require.Contains(t, w.Body.String(), errRemoteDraftUnsupported.Error())
	_, err := GetModel("remote-child")
	require.Error(t, err)
}
