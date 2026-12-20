"""Read-only adapter for a cached Qwen tokenizer.json and its stored Jinja template."""
from __future__ import annotations
import json
from pathlib import Path
from tokenizers import Tokenizer
from jinja2 import Environment

class CachedTokenizerAdapter:
    def __init__(self,snapshot: str|Path,model_name: str,revision: str):
        self.snapshot=Path(snapshot)
        self.name_or_path=model_name
        self.revision=revision
        config=json.loads((self.snapshot/"tokenizer_config.json").read_text(encoding="utf-8"))
        self.chat_template=config.get("chat_template")
        if not isinstance(self.chat_template,str): raise ValueError("cached tokenizer has no string chat template")
        self.tokenizer=Tokenizer.from_file(str(self.snapshot/"tokenizer.json"))
        self.template=Environment(autoescape=False).from_string(self.chat_template)

    def apply_chat_template(self,messages,*,tokenize=False,add_generation_prompt=True):
        rendered=self.template.render(messages=messages,add_generation_prompt=add_generation_prompt,
            bos_token=None,eos_token=None,tools=None)
        if tokenize: return self.encode_with_offsets(rendered)[0]
        return rendered

    def encode_with_offsets(self,text):
        enc=self.tokenizer.encode(text,add_special_tokens=False)
        return tuple(enc.ids),tuple((int(a),int(b)) for a,b in enc.offsets)
