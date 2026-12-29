package llm

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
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
	if err := ctx.Err(); err != nil {
		return nil, err
	}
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
	// A progress callback may unwind during shutdown. Always stop and reap
	// the helper, including on malformed or truncated replies.
	waited := false
	defer func() {
		if !waited {
			cancel()
			_ = cmd.Wait()
		}
	}()
	results, err := readTemplateProbe(ctx, output, len(attempts), progress)
	if err != nil {
		return nil, err
	}
	err = cmd.Wait()
	waited = true
	if ctx.Err() != nil {
		return nil, ctx.Err()
	}
	if err != nil {
		return nil, err
	}
	return results, nil
}

func readTemplateProbe(ctx context.Context, output io.Reader, count int, progress func(int)) ([]TemplateProbeResult, error) {
	scanner := bufio.NewScanner(output)
	// A JSON-escaped response can be larger than the renderer's prompt limit.
	scanner.Buffer(make([]byte, 4096), 1<<20)
	results := make([]TemplateProbeResult, 0, count)
	for scanner.Scan() {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		// The renderer emits either a prompt (possibly empty) or a rejection.
		// A missing result must not be cached as a successful negative probe.
		var reply struct {
			Prompt   *string `json:"prompt"`
			Rejected bool    `json:"rejected"`
		}
		if len(results) >= count || json.Unmarshal(scanner.Bytes(), &reply) != nil || reply.Rejected == (reply.Prompt != nil) {
			return nil, errors.New("invalid template probe response")
		}
		result := TemplateProbeResult{Rejected: reply.Rejected}
		if reply.Prompt != nil {
			result.Prompt = *reply.Prompt
		}
		results = append(results, result)
		if progress != nil {
			progress(len(results))
		}
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if err := scanner.Err(); err != nil {
		return nil, err
	}
	if len(results) != count {
		return nil, errors.New("incomplete template probe response")
	}
	return results, nil
}
