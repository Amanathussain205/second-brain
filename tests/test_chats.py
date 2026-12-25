import tempfile
import unittest
from pathlib import Path

from src.generation.chat_store import adopt_old_chat, get_chat_path, list_chats, load_chat, new_chat_id, save_chat

CHAT = [{"role": "user", "content": "First\nquestion"}, {"role": "assistant", "content": "Answer"}]


class ChatsTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.chats = self.root / "chats"

    def test_list_is_newest_first(self):
        self.assertEqual(list_chats(self.chats), {})
        for chat_id in ("20260101-100000-aaaaaa", "20260201-100000-bbbbbb"):
            save_chat(get_chat_path(self.chats, chat_id), CHAT)
        self.assertEqual(list(list_chats(self.chats).items())[0], ("20260201-100000-bbbbbb", "First question"))

    def test_old_single_chat_is_kept(self):
        old = self.root / "chat_history.json"
        save_chat(old, CHAT)
        adopt_old_chat(old, self.chats)
        adopt_old_chat(old, self.chats)
        self.assertFalse(old.exists())
        (chat_id,) = list_chats(self.chats)
        self.assertEqual(load_chat(get_chat_path(self.chats, chat_id)), CHAT)

    def test_ids_from_the_address_cannot_leave_the_folder(self):
        get_chat_path(self.chats, new_chat_id())
        for bad in ("../../.env", "", "20260101-100000-aaaaaa/../x"):
            with self.assertRaises(ValueError):
                get_chat_path(self.chats, bad)


if __name__ == "__main__":
    unittest.main()
