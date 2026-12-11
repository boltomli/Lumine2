"""The server and the client must agree on the action protocol.

The two packages ship separately -- the client runs on the player's machine,
the server on the GPU or Apple box -- so the protocol tables exist twice and
neither side can import the other.  This test is what keeps the copies
honest: the server has to accept exactly the replies the client can parse,
and both have to read the same key names, the same limits and the same batch
size.

See ``server/docs/CONTRACT.md`` for the client/server split.
"""

import sys
import unittest
from pathlib import Path

SERVER_ROOT = Path(__file__).resolve().parents[1]
CLIENT_ROOT = SERVER_ROOT.parent / "client"
if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))
if str(CLIENT_ROOT) not in sys.path:
    sys.path.insert(0, str(CLIENT_ROOT))

from sash.protocol import action_validation as server_protocol
from lumine2_client.model import action_protocol as client_protocol


# One entry per shape a reply can have.  "valid" is the shared verdict: the
# server must accept the reply and the client must be able to execute it.
REPLIES = [
    ("<|action_start|>0 0 0<|action_sep|><|action_end|>", True),
    ("<|action_start|>0 0 0<|action_sep|>E<|action_end|>", True),
    ("<|action_start|>10 -20 3<|action_sep|>E<|action_sep|>Shift<|action_sep|>Space<|action_end|>", True),
    ("<|thought_start|>plan<|thought_end|><|action_start|>1 2 0<|action_sep|>E<|action_end|>", True),
    ("<|action_start|>0 0 0<|action_sep|><|action_end|><|im_end|>", True),
    ("<|action_start|>0 0 0<|action_sep|>Esc<|action_end|>", True),
    ("<|action_start|>-1 -1 -1<|action_sep|>A<|action_end|>", True),
    ("<|action_start|>0 0 0 <|action_sep|> E <|action_end|>", True),
    ("<|action_start|>0 0 0<|action_end|>", False),
    ("<|action_start|>0 0 0<|action_sep|>E<|action_sep|>E<|action_sep|>E<|action_sep|>E"
     "<|action_sep|>E<|action_sep|>E<|action_sep|>E<|action_end|>", False),
    ("<|action_start|>0 0 0<|action_sep|>Foo<|action_end|>", False),
    ("<|action_start|>10001 0 0<|action_sep|><|action_end|>", False),
    ("<|action_start|>0 0 121<|action_sep|><|action_end|>", False),
    ("<|action_start|>0 0<|action_sep|><|action_end|>", False),
    ("<|action_start|>0 0 0<|action_sep|>E", False),
    ("<|action_start|>0 0 0<|action_sep|>E<|action_end|>"
     "<|action_start|>0 0 0<|action_sep|>E<|action_end|>", False),
    ("<|action_start|>0 0 0<|action_sep|>E<|action_end|>trailing", False),
    ("no action at all", False),
]


class ProtocolParityTests(unittest.TestCase):
    def test_the_two_copies_describe_the_same_protocol(self):
        self.assertEqual(server_protocol.NUM_CHUNK, client_protocol.NUM_CHUNK)
        self.assertEqual(server_protocol.FORMAT_MAPPING, client_protocol.FORMAT_MAPPING)
        self.assertEqual(server_protocol.MAX_MOUSE_DELTA, client_protocol.MAX_MOUSE_DELTA)
        self.assertEqual(server_protocol.MAX_WHEEL_DELTA, client_protocol.MAX_WHEEL_DELTA)

    def test_the_server_accepts_exactly_what_the_client_can_execute(self):
        for reply, valid in REPLIES:
            with self.subTest(reply=reply):
                try:
                    server_protocol.validate_action_reply(reply)
                    server_ok = True
                except ValueError:
                    server_ok = False
                try:
                    client_protocol.parse_output(reply)
                    client_ok = True
                except ValueError:
                    client_ok = False
                self.assertEqual(server_ok, valid)
                self.assertEqual(client_ok, valid)

    def test_both_sides_read_the_same_thought(self):
        for reply, valid in REPLIES:
            if not valid:
                continue
            with self.subTest(reply=reply):
                parsed = server_protocol.validate_action_reply(reply)
                thought, _actions = client_protocol.parse_output(reply)
                self.assertEqual(parsed["thought"], thought)

    def test_the_server_reports_the_batch_totals_without_splitting_them(self):
        # The mouse numbers are batch totals; only the client spreads them
        # over the frames, because only the client presses the keys.
        parsed = server_protocol.validate_action_reply(
            "<|action_start|>10 -20 3<|action_sep|>E<|action_end|>")
        self.assertEqual(parsed["mouse"], (10, -20, 3))
        self.assertEqual(parsed["slices"], [["e"]])
        _, actions = client_protocol.parse_output(
            "<|action_start|>10 -20 3<|action_sep|>E<|action_end|>")
        self.assertEqual(len(actions), client_protocol.NUM_CHUNK)
        self.assertEqual(sum(slice_[0][0] for slice_ in actions), 10)
        self.assertEqual(sum(slice_[0][1] for slice_ in actions), -20)

    def test_the_grammar_keys_are_a_subset_of_the_protocol_keys(self):
        from sash.protocol.action_grammar import ALLOWED_KEYS
        known = set(server_protocol.FORMAT_MAPPING)
        self.assertTrue(set(ALLOWED_KEYS).issubset(known))


if __name__ == "__main__":
    unittest.main()
