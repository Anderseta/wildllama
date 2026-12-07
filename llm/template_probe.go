package llm

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"os/exec"
	"time"
)

type TemplateProbeAttempt struct {
	Thinking bool   `json:"enable_thinking"`
	Effort   string `json:"reasoning_effort,omitempty"`
}

type TemplateProbeResult struct {
	Prompt   string `json:"prompt"`
	Rejected bool   `json:"rejected"`
}

// ProbeChatTemplate invokes the CPU-only Jinja helper. It never starts an
// inference runner, and the helper receives neither model paths nor chat data.
func ProbeChatTemplate(ctx context.Context, source string, attempts []TemplateProbeAttempt, progress func(int)) ([]TemplateProbeResult, error) {
	exe, _, err := findLlamaCppBinary("llama-template-probe", defaultLlamaCppBinarySearch())
	if err != nil {
		return nil, err
	}
	input, err := json.Marshal(struct {
		Template string                 `json:"template"`
		Attempts []TemplateProbeAttempt `json:"attempts"`
	}{source, attempts})
	if err != nil {
		return nil, err
	}
	ctx, cancel := context.WithTimeout(ctx, 4*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, exe)
	cmd.SysProcAttr = LlamaServerSysProcAttr
	cmd.Stdin = bytes.NewReader(input)
	output, err := cmd.StdoutPipe()
	if err != nil {
		return nil, err
	}
	if err := cmd.Start(); err != nil {
		return nil, err
	}
	scanner := bufio.NewScanner(output)
	// A JSON-escaped response can be larger than the renderer's prompt limit.
	scanner.Buffer(make([]byte, 4096), 1<<20)
	results := make([]TemplateProbeResult, 0, len(attempts))
	for scanner.Scan() {
		var result TemplateProbeResult
		if len(results) >= len(attempts) || json.Unmarshal(scanner.Bytes(), &result) != nil {
			cancel()
			_ = cmd.Wait()
			return nil, errors.New("invalid template probe response")
		}
		results = append(results, result)
		if progress != nil {
			progress(len(results))
		}
	}
	if err := scanner.Err(); err != nil {
		cancel()
		_ = cmd.Wait()
		return nil, err
	}
	if err := cmd.Wait(); err != nil {
		return nil, err
	}
	if len(results) != len(attempts) {
		return nil, errors.New("incomplete template probe response")
	}
	return results, nil
}
