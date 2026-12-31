package llm

import (
	"bytes"
	"fmt"
	"regexp"
	"strconv"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/envconfig"
)

var moeRAMWeightLimitRegex = regexp.MustCompile(`moe_ram: host weight budget = (\d+) bytes`)

// Match only a complete native mapping line. Any other spelling is left
// to bufferSizeRegex, including unusual spacing and decorated diagnostics.
func managedRangeBytes(line []byte) (uint64, bool) {
	raw := mappedWeightValue(line)
	if len(raw) == 0 {
		return 0, false
	}
	return memoryBytesFromMiB(raw)
}

// Never replace a valid native sample with a truncated byte count. In
// particular, a finite float64 can overflow uint64 after MiB conversion.
func memoryBytesFromMiB(raw []byte) (uint64, bool) {
	mib, err := strconv.ParseFloat(string(raw), 64)
	if err != nil || !(mib >= 0 && mib < 1<<44) {
		return 0, false
	}
	return uint64(mib * bytesPerMiB), true
}

// Only a plain success record can bypass diagnostic scanning. An error
// prefixed to the very same line must still reach both error collectors.
func plainMappedWeightLine(line []byte) bool {
	return len(mappedWeightValue(line)) > 0
}

func mappedWeightValue(line []byte) []byte {
	prefix, rest, ok := bytes.Cut(line, []byte("load_tensors:"))
	if !ok || (len(prefix) > 0 && prefix[len(prefix)-1] != ' ') {
		return nil
	}
	for _, c := range prefix {
		if (c < '0' || c > '9') && c != '.' && c != ' ' && c != 'I' && c != '\t' {
			return nil
		}
	}
	raw, ok := bytes.CutPrefix(bytes.TrimSpace(rest), []byte("CPU_Mapped model buffer size ="))
	if !ok {
		return nil
	}
	raw, ok = bytes.CutSuffix(raw, []byte(" MiB"))
	if !ok {
		return nil
	}
	raw = bytes.TrimLeft(raw, " \t")
	for _, ch := range raw {
		if (ch < '0' || ch > '9') && ch != '.' {
			return nil
		}
	}
	return raw
}

const (
	expertModeEnv     = "WILDLLAMA_MOE_FILE_EXPERTS"
	legacyResidentEnv = "WILDLLAMA_MOE_RESIDENT_WEIGHTS"
)

// The native loader reads both environment names. Resolve once against the
// actual model and budget so that clearing a profile cannot revive an old
// process-wide resident setting. Explicit conflicting requests fail early.
func resolveExpertReadMode(opts api.Options, experts uint64, budgeted bool) (string, error) {
	if experts == 0 {
		return "", nil
	}
	mode, explicit := opts.RunnerEnv[expertModeEnv]
	if !explicit {
		mode = envconfig.Var(expertModeEnv)
		if mode == "" && envconfig.Var(legacyResidentEnv) == "1" {
			mode = "resident"
		}
	}
	exclusive := opts.GPUExclusive != nil && *opts.GPUExclusive
	if !budgeted || exclusive {
		if explicit && mode == "resident" {
			return "", fmt.Errorf("resident MoE weights require a positive moe_ram_limit_mib and gpu_exclusive disabled")
		}
		return "", nil
	}
	return mode, nil
}

func setExpertReadEnvironment(env map[string]string, mode string) {
	env[expertModeEnv] = mode
	env[legacyResidentEnv] = ""
	if mode == "resident" {
		env[legacyResidentEnv] = "1"
	}
	// The resolved CLI value is authoritative, including explicit zero.
	env["LLAMA_ARG_MOE_RAM_LIMIT_MIB"] = ""
}

func moeRAMLimitSetting(opts api.Options) string {
	if opts.MoeRAMLimitMiB != nil {
		return strconv.Itoa(*opts.MoeRAMLimitMiB)
	}
	if value, exists := opts.RunnerEnv["LLAMA_ARG_MOE_RAM_LIMIT_MIB"]; exists {
		return value
	}
	if raw := envconfig.Var("OLLAMA_MOE_RAM_LIMIT_MIB"); raw != "" {
		return raw
	}
	return envconfig.Var("LLAMA_ARG_MOE_RAM_LIMIT_MIB")
}

func appendMoeRAMLimitArgs(args []string, opts api.Options, experts uint64) ([]string, error) {
	raw := moeRAMLimitSetting(opts)
	if raw == "" {
		return args, nil
	}
	value, err := strconv.ParseUint(raw, 10, 32)
	if err != nil || value > 2097151 {
		return nil, fmt.Errorf("MoE RAM weight limit must be an integer between 0 and 2097151 MiB")
	}
	// A server default applies only to MoE; explicit model settings are checked by the motor.
	if experts == 0 && opts.MoeRAMLimitMiB == nil {
		value = 0
	}
	return append(args, "--moe-ram-limit-mib", strconv.FormatUint(value, 10)), nil
}

func appendWarmupArgs(args []string) ([]string, error) {
	raw := envconfig.Var("LLAMA_ARG_NO_WARMUP")
	if raw == "" {
		return args, nil
	}
	disabled, err := strconv.ParseBool(raw)
	if err != nil {
		return nil, fmt.Errorf("LLAMA_ARG_NO_WARMUP must be a boolean: %w", err)
	}
	if disabled {
		args = append(args, "--no-warmup")
	}
	return args, nil
}
