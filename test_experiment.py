import io
import json
import unittest
from unittest.mock import MagicMock, patch

import experiment


class ExperimentTests(unittest.TestCase):
    def embed_reply(self, data):
        response = io.BytesIO(data)
        response.status = 200
        with patch.object(experiment, "HTTPConnection") as connection:
            connection.return_value.getresponse.return_value = response
            return experiment.embed(["original", "accurate", "changed"])

    def test_normal_reply(self):
        vectors = [[0.6, 0.8]] * 3
        self.assertEqual(self.embed_reply(json.dumps({"embeddings": vectors}).encode()), vectors)

    def test_invalid_replies(self):
        for data in (b"[]",
                     b'{"embeddings":[[],[],[]]}', b'{"embeddings":[[0],[1,0],[0]]}',
                     b'{"embeddings":[[NaN],[0],[1]]}', b'{"embeddings":[[true],[0],[1]]}'):
            with self.subTest(data=data[:30]), self.assertRaises(ValueError):
                self.embed_reply(data)

    def test_reply_limit(self):
        data = b'{"embeddings":[[1],[1],[1]]}'.ljust(experiment.MAX_REPLY_BYTES)
        self.assertEqual(self.embed_reply(data), [[1]] * 3)
        with self.assertRaisesRegex(ValueError, "size limit"):
            self.embed_reply(data + b" ")

    def test_display_preserves_text_and_escapes_line_breaks(self):
        self.assertEqual(experiment.display("café\nroom\t214"), "café\\nroom\\t214")

    def test_dataset_limits_precede_embedding(self):
        header = b"topic,original,accurate,changed\n"
        for data, reason in ((b"x" * (experiment.MAX_CSV_BYTES + 1), "1 MiB"),
                             (header + b"a,b,c,d\n" * (experiment.MAX_NOTICES + 1), "rows")):
            path = MagicMock()
            path.open.return_value = io.BytesIO(data)
            with patch.object(experiment, "DATA_FILE", path), patch.object(experiment, "embed") as embed:
                with self.assertRaisesRegex(ValueError, reason):
                    experiment.main()
                embed.assert_not_called()


if __name__ == "__main__":
    unittest.main()
