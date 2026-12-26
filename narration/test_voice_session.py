import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import worker
from voice_engines import IndexVoice, INDEX_EMOTIONS, QwenVoice


class VoiceSessionTest(unittest.TestCase):
    def test_replaced_qwen_reference_does_not_reuse_the_previous_voice(self):
        meta = dict(st_dev=1, st_size=4096, st_mtime_ns=2, st_ctime_ns=3)
        with patch.object(Path, "stat", side_effect=[Mock(**meta, st_ino=4), Mock(**meta, st_ino=5)]):
            first = QwenVoice.identity("reference.wav")
            self.assertNotEqual(first, QwenVoice.identity("reference.wav"))

    def test_index_directions_use_the_native_emotion_order(self):
        import sys
        engine = IndexVoice.__new__(IndexVoice)
        engine.model = Mock()
        engine.model.infer.side_effect = lambda **kwargs: Path(kwargs["output_path"]).write_text("fixture")
        with (TemporaryDirectory() as directory, patch.object(engine, "wav", return_value="speaker.wav"),
              patch.dict(sys.modules, {"soundfile": Mock()})):
            for i, emotion in enumerate(INDEX_EMOTIONS):
                engine.speak("Hello", "speaker.wav", "", {"emotion": emotion, "strength": .4},
                             Path(directory), Mock(), Mock())
                call = engine.model.infer.call_args.kwargs
                self.assertEqual(call["emo_vector"], [float(k == i) for k in range(8)])
                self.assertEqual(call["emo_alpha"], .4)

    def test_index_missing_result_cannot_replay_the_previous_chunk(self):
        import sys
        engine = IndexVoice.__new__(IndexVoice)
        engine.model = Mock()
        # Emulate a native call returning normally without writing its output.
        def infer(*, text, output_path, **kwargs):
            if text == "first":
                Path(output_path).write_text(text)
        engine.model.infer.side_effect = infer
        sf = Mock()
        sf.read.side_effect = lambda file, **kwargs: Path(file).read_text()
        with (TemporaryDirectory() as directory, patch.object(engine, "wav", return_value="speaker.wav"),
              patch.dict(sys.modules, {"soundfile": sf})):
            def speak(text):
                return engine.speak(text, "speaker.wav", "", {}, Path(directory), Mock(), Mock())
            self.assertEqual(speak("first"), "first")
            with self.assertRaisesRegex(RuntimeError, "não produziu áudio"):
                speak("second")
            self.assertIsNone(engine.model.gr_progress)
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_preview_read_and_video_share_one_engine_until_eof(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            engine = Mock()
            engine.model.device = "cuda:0"
            lines = []
            for i, stage in enumerate(("preview", "preview", "read", "synth")):
                job = root / str(i)
                job.mkdir()
                (job / "request.json").write_text(json.dumps({"engine": "qwen"}))
                lines.append(json.dumps({"stage": stage, "dir": str(job)}))
            with (patch.object(worker.sys, "stdin", io.StringIO("\n".join(lines))),
                  patch.object(worker, "make_voice", return_value=engine) as create,
                  patch.object(worker, "synth") as synth,
                  patch.object(worker, "read_aloud") as read,
                  patch("sys.stdout", new_callable=io.StringIO) as output):
                worker.voice_session(root, "tts")
            create.assert_called_once_with(root, False)
            self.assertEqual([call.kwargs["engine"] for call in synth.call_args_list], [engine] * 3)
            self.assertIs(read.call_args.args[-1], engine)
            self.assertEqual(output.getvalue().count('@voice-done {"device": "cuda:0"}'), 4)


if __name__ == "__main__":
    unittest.main()
