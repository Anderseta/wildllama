"""Qwen voice prompts, expression vectors and optional IndexTTS2 synthesis."""
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

QWEN = "Qwen3-TTS-12Hz-1.7B-Base"
INDEX = "IndexTTS-2"
ASR = "Qwen3-ASR-0.6B"
EMOTIONS = {"happy": 1.5, "sad": 2.5, "angry": 2.5}
INDEX_EMOTIONS = ("happy", "angry", "sad", "afraid", "disgusted", "melancholic", "surprised", "calm")


def transcribe(root, reference, work, read_reference, load_model, progress):
    progress(5, "Iniciando o reconhecedor de fala")
    from qwen_asr import Qwen3ASRModel
    progress(18, "Lendo e convertendo a amostra para áudio mono")
    samples = read_reference(reference, work)
    duration = len(samples[0]) / samples[1]
    progress(30, f"Carregando os pesos do Qwen3-ASR · amostra de {duration:.1f} s")
    asr = load_model(Qwen3ASRModel, root / ASR)
    progress(62, "Extraindo as características da fala e codificando o áudio")
    # Transformers does not know the output length before the stop token. Count
    # actual decoder iterations without copying CUDA tensors back to the host.
    steps = 0
    def decoded(_module, _inputs, _outputs):
        nonlocal steps
        steps += 1
        if steps == 1 or steps % 8 == 0:
            percent = 66 + int(29 * steps / (steps + max(1, duration * 3)))
            progress(percent, f"Reconhecendo a fala · passo {steps} de decodificação")
    hook = asr.model.thinker.register_forward_hook(decoded)
    try:
        result = asr.transcribe(audio=samples, language=None)
    finally:
        hook.remove()
    progress(97, "Conferindo o texto reconhecido")
    text = result[0].text.strip() if result else ""
    if not text:
        raise ValueError("O ASR não reconheceu fala na amostra.")
    return text


class QwenVoice:
    def __init__(self, root, load_model):
        from qwen_tts import Qwen3TTSModel
        self.model = load_model(Qwen3TTSModel, root / QWEN)
        from qwen_codec import optimize_codec
        from qwen_talker import optimize_talker
        optimize_codec(self.model.model.talker)
        optimize_talker(self.model.model.talker)
        self.root = root
        self.prompt = lru_cache(maxsize=4)(self._prompt)
        self.saved_prompt = lru_cache(maxsize=1)(self._saved_prompt)
        self.vectors = {}

    @staticmethod
    def identity(file):
        stat = Path(file).stat()
        return file, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns

    def _prompt(self, identity, transcript, read_reference):
        samples = read_reference(identity[0], None)
        return self.model.create_voice_clone_prompt(ref_audio=samples, ref_text=transcript or None,
                                                   x_vector_only_mode=not transcript)

    def save_voice(self, target, reference, transcript, work, read_reference, progress):
        from safetensors.torch import save_file
        progress(41, "Lendo e convertendo a amostra")
        progress(58, "Preparando a identidade e as características da voz")
        item, = self.prompt(self.identity(reference), transcript, read_reference)
        progress(84, "Gravando a voz preparada")
        tensors = {"speaker": item.ref_spk_embedding.detach().cpu().contiguous()}
        if item.icl_mode:
            tensors["codes"] = item.ref_code.detach().cpu().contiguous()
        save_file(tensors, str(target), metadata={"format": "wildllama-qwen-voice-v1", "model": QWEN,
                  "mode": "icl" if item.icl_mode else "speaker", "text": item.ref_text or ""})

    def _saved_prompt(self, identity):
        file = identity[0]
        from safetensors import safe_open
        from qwen_tts import VoiceClonePromptItem
        with safe_open(str(file), framework="pt", device="cpu") as voice:
            meta = voice.metadata() or {}
            if (meta.get("format") != "wildllama-qwen-voice-v1" or meta.get("model") != QWEN
                    or meta.get("mode") not in ("icl", "speaker")):
                raise ValueError("A voz salva é incompatível com este Qwen.")
            icl = meta["mode"] == "icl"
            return [VoiceClonePromptItem(ref_spk_embedding=voice.get_tensor("speaker"),
                    ref_code=voice.get_tensor("codes") if icl else None, x_vector_only_mode=not icl,
                    icl_mode=icl, ref_text=meta["text"] if icl else None)]

    def speak(self, text, reference, transcript, settings, work, read_reference, report):
        import torch
        profile = settings.get("voiceProfile")
        prompt = self.saved_prompt(self.identity(profile)) if profile else self.prompt(self.identity(reference), transcript, read_reference)
        emotion, strength = settings.get("emotion"), settings.get("strength", 0)
        if emotion in EMOTIONS and strength > 0:
            if emotion not in self.vectors:
                file = self.root / "emotion-vectors" / f"tau_{emotion}_avg4spk.pt"
                if not file.is_file():
                    raise ValueError("Instale os vetores experimentais de expressão do Qwen.")
                self.vectors[emotion] = torch.load(file, map_location="cpu", weights_only=True)["tau"]
            base = prompt[0].ref_spk_embedding
            delta = self.vectors[emotion].to(base).reshape_as(base)
            prompt = [replace(prompt[0], ref_spk_embedding=base + EMOTIONS[emotion] * strength * delta)]
        blocks = 0
        def count(_module, _inputs, _outputs):
            nonlocal blocks
            blocks += 1
            if blocks % 24 == 0:
                report(blocks / (blocks + max(16, len(text.split()) * 5)), f"{blocks} blocos de áudio")
        hook = self.model.model.talker.register_forward_hook(count)
        try:
            with torch.inference_mode():
                audios, rate = self.model.generate_voice_clone(text=text, language="English", voice_clone_prompt=prompt)
            return audios[0], rate
        finally:
            hook.remove()


class IndexVoice:
    def __init__(self, root):
        import torch
        from indextts.infer_v2 import IndexTTS2
        directory = root / INDEX
        cache = directory / "hf_cache"
        aux = {"w2v_bert": str(cache/"w2v-bert-2.0"), "semantic_codec": str(cache/"semantic_codec_model.safetensors"),
               "campplus": str(cache/"campplus_cn_common.bin"), "bigvgan": str(cache/"bigvgan")}
        self.model = IndexTTS2(cfg_path=str(directory/"config.yaml"), model_dir=str(directory),
                               use_fp16=torch.cuda.is_available(), use_cuda_kernel=False, use_qwen_emo=False, aux_paths=aux)
        self.references = {}

    def wav(self, path, work, read_reference):
        import soundfile as sf
        if path not in self.references:
            samples, rate = read_reference(path, work)
            file = work / f"index-reference-{len(self.references)}.wav"
            sf.write(file, samples, rate)
            self.references[path] = str(file)
        return self.references[path]

    def speak(self, text, reference, transcript, settings, work, read_reference, report):
        import soundfile as sf
        base = self.wav(reference, work, read_reference)
        style = settings.get("reference")
        emotion = settings.get("emotion")
        strength = settings.get("strength", 1)
        options = {}
        if style:
            options = {"emo_audio_prompt": self.wav(style, work, read_reference), "emo_alpha": strength}
        elif emotion in INDEX_EMOTIONS and strength > 0:
            vector = [float(label == emotion) for label in INDEX_EMOTIONS]
            options = {"emo_vector": vector, "emo_alpha": strength}
        # A normal return without output must not repeat the previous chunk.
        output = work / f"index-output-{uuid4().hex}.wav"
        def on_progress(value, desc=""):
            label = "preparando a interpretação" if value < 0.1 else (
                "processando o texto" if value < 0.2 else "sintetizando a fala" if value < 0.9 else "finalizando o áudio")
            report(float(value), label)
        self.model.gr_progress = on_progress
        try:
            self.model.infer(spk_audio_prompt=base, text=text, output_path=str(output), verbose=False, **options)
            if not output.is_file() or not output.stat().st_size:
                raise RuntimeError("O IndexTTS não produziu áudio para este trecho.")
            return sf.read(str(output), dtype="float32")
        finally:
            self.model.gr_progress = None
            output.unlink(missing_ok=True)
