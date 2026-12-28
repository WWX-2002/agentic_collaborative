import base64
import json
import mimetypes
import os
import re
from contextlib import ExitStack, contextmanager


def _encode_img(image_path):
    with open(image_path, "rb") as image_file:
        encoded = base64.b64encode(image_file.read()).decode("ascii")
    mime_type = mimetypes.guess_type(image_path)[0] or "image/png"
    return f"data:{mime_type};base64," + encoded


def extract_json(text):
    if not isinstance(text, str) or not text.strip():
        return None
    decoder = json.JSONDecoder()
    for match in re.finditer(r"[\[{]", text):
        try:
            return decoder.raw_decode(text, match.start())[0]
        except json.JSONDecodeError:
            continue
    return None


def _chat(client, model, system, text, image_paths=None, temperature=0.2):
    content = [{"type": "text", "text": text}]
    for index, entry in enumerate(image_paths or []):
        if isinstance(entry, (tuple, list)) and len(entry) == 2:
            label, path = entry
        else:
            label, path = f"Image {index + 1}", entry
        if not path or not os.path.isfile(path):
            raise FileNotFoundError(f"Missing requested view: {path}")
        content.extend([
            {"type": "text", "text": f"\n{label}"},
            {"type": "image_url", "image_url": {"url": _encode_img(path)}},
        ])
    response = client.chat.completions.create(
        model=model,
        temperature=temperature,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": content}],
    )
    return response.choices[0].message.content or ""


@contextmanager
def model_clients(args):
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise SystemExit("Install the dependencies with python -m pip install -r requirements.txt") from exc

    with ExitStack() as stack:
        client = stack.enter_context(OpenAI(api_key=args.openai_api_key, base_url=args.openai_api_base))
        perception_client = client
        if args.perception_openai_api_base:
            perception_client = stack.enter_context(OpenAI(
                api_key=args.perception_openai_api_key or "EMPTY",
                base_url=args.perception_openai_api_base,
            ))
        yield client, perception_client
