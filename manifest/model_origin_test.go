package manifest

import (
	"errors"
	"os"
	"testing"

	"github.com/ollama/ollama/types/model"
)

func TestLocalizeModelNamesPreservesManifestAndOrigin(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	source := model.ParseName("huggingface.co/Author/Model:Q8")
	data := []byte(`{"schemaVersion":2}`)
	if err := WriteManifestData(source, data); err != nil {
		t.Fatal(err)
	}
	for attempt, want := range []int{1, 0} {
		count, err := LocalizeModelNames()
		if err != nil || count != want {
			t.Fatalf("attempt %d: %d %v", attempt, count, err)
		}
	}
	if actual, err := ReadManifestData(source.LocalName()); err != nil || string(actual) != string(data) {
		t.Fatalf("manifest lost: %s %v", actual, err)
	}
	if _, err := ReadManifestData(source); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("old name retained: %v", err)
	}
	if origin := ModelOrigin(source.LocalName()); origin != source.DisplayShortest() {
		t.Fatalf("origin lost: %s", origin)
	}
}

func TestLocalizeModelNamesRejectsConflictingContent(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	source := model.ParseName("huggingface.co/Author/Model:Q8")
	for name, data := range map[model.Name]string{source: `{"schemaVersion":2}`, source.LocalName(): `{"schemaVersion":1}`} {
		if err := WriteManifestData(name, []byte(data)); err != nil {
			t.Fatal(err)
		}
	}
	if _, err := LocalizeModelNames(); err == nil {
		t.Fatal("overwrote conflicting local model")
	}
	for name := range map[model.Name]bool{source: true, source.LocalName(): true} {
		if _, err := ReadManifestData(name); err != nil {
			t.Fatal(err)
		}
	}
}

func TestLocalizeModelNamesKeepsPublishedOriginAndAnchor(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	source := model.ParseName("hf.co/Author/Model:Q8")
	target := source.LocalName()
	record := ModelOriginRecord{Source: "huggingface.co/Author/Model:Q8"}
	data := mustMarshal(t, Manifest{SchemaVersion: 2})
	for _, n := range []model.Name{source, target} {
		if err := WriteManifestData(n, data); err != nil {
			t.Fatal(err)
		}
	}
	if err := WriteLegacyManifestData(target, data); err != nil {
		t.Fatal(err)
	}
	if err := SetModelOrigin(target, record); err != nil {
		t.Fatal(err)
	}
	if count, err := LocalizeModelNames(); count != 1 || err != nil {
		t.Fatalf("localize: %d %v", count, err)
	}
	if got := ModelOrigin(target); got != record.Source {
		t.Errorf("existing origin changed to %s", got)
	}
	path, err := LegacyPathForName(target)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(path); err != nil {
		t.Errorf("removed existing anchor: %v", err)
	}
}
