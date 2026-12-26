package model

// HuggingFaceSelection identifies the files used by a GGUF pull. A nil
// projector allows automatic selection. "none" explicitly requests text only.
type HuggingFaceSelection struct {
	File      string  `json:"hf_file,omitempty"`
	Projector *string `json:"hf_projector,omitempty"`
	Draft     string  `json:"hf_draft,omitempty"`
	Revision  string  `json:"hf_revision,omitempty"`
}
