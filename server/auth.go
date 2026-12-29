package server

import (
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/auth"
	"github.com/ollama/ollama/internal/streamio"
)

type registryChallenge struct {
	Realm   string
	Service string
	Scope   string
}

func (r registryChallenge) URL() (*url.URL, error) {
	redirectURL, err := url.Parse(r.Realm)
	if err != nil {
		return nil, err
	}

	values := redirectURL.Query()
	values.Add("service", r.Service)
	for _, s := range strings.Split(r.Scope, " ") {
		values.Add("scope", s)
	}

	values.Add("ts", strconv.FormatInt(time.Now().Unix(), 10))

	nonce, err := auth.NewNonce(rand.Reader, 16)
	if err != nil {
		return nil, err
	}

	values.Add("nonce", nonce)

	redirectURL.RawQuery = values.Encode()
	return redirectURL, nil
}

func getAuthorizationToken(ctx context.Context, challenge registryChallenge, originalHost string) (string, error) {
	redirectURL, err := challenge.URL()
	if err != nil {
		return "", fmt.Errorf("%w: %w", errUnauthorized, err)
	}

	// Validate that the realm host matches the original request host to prevent sending tokens cross-origin.
	if redirectURL.Host != originalHost {
		return "", fmt.Errorf("%w: realm host %q does not match original host %q", errUnauthorized, redirectURL.Host, originalHost)
	}

	sha256sum := sha256.Sum256(nil)
	data := []byte(fmt.Sprintf("%s,%s,%s", http.MethodGet, redirectURL.String(), base64.StdEncoding.EncodeToString([]byte(hex.EncodeToString(sha256sum[:])))))

	headers := make(http.Header)
	signature, err := auth.Sign(ctx, data)
	if err != nil {
		return "", err
	}

	headers.Add("Authorization", signature)

	response, err := makeRequest(ctx, http.MethodGet, redirectURL, headers, nil, &registryOptions{})
	if err != nil {
		return "", err
	}
	defer response.Body.Close()

	return readRegistryToken(response)
}

func readRegistryToken(response *http.Response) (string, error) {
	if response.StatusCode < http.StatusBadRequest && response.StatusCode != http.StatusOK {
		// A partial token must never become part of a diagnostic.
		return "", fmt.Errorf("incomplete registry token response: HTTP %d", response.StatusCode)
	}
	const limit = 1 << 20
	body, err := streamio.ReadPrefix(response.Body, limit+1)
	if err != nil {
		return "", fmt.Errorf("%d: %w", response.StatusCode, err)
	}

	if response.StatusCode != http.StatusOK {
		status := fmt.Errorf("%d: %s", response.StatusCode, body[:min(len(body), 64<<10)])
		if response.StatusCode == http.StatusUnauthorized || response.StatusCode == http.StatusForbidden {
			return "", fmt.Errorf("%w: %v", errUnauthorized, status)
		}
		return "", status
	}
	if len(body) > limit {
		return "", fmt.Errorf("%w: oversized registry token response", errUnauthorized)
	}

	var token api.TokenResponse
	if err := json.Unmarshal(body, &token); err != nil {
		return "", err
	}
	if strings.TrimSpace(token.Token) == "" {
		return "", fmt.Errorf("%w: empty registry token", errUnauthorized)
	}

	return token.Token, nil
}
