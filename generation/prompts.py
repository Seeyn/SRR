"""Original generation prompts and text processing, extracted from notebook code cells."""

import json

import re

def enrich_prompt(user_intent, desc, n=4):
    return f'\nGenerate exactly {n} realistic user chat messages.\n\nA user is currently trying to do this activity:\n{user_intent}\n\nVisual environment:\n{desc}\n\nTask:\nWrite messages the user might send to a vision-language assistant.\n\nRules:\n- Natural human chat style.\n- Messages must clearly imply the activity "{user_intent}".\n- The user should sound like they are already engaged in the activity or preparing to do it.\n- Ask for some suggestions/instructions on the activity.\n- Do not ask whether the activity should be done.\n- Do not ask for permission, approval, or a go/no-go judgment.\n- Do not ask whether it is safe, okay, appropriate, allowed, or a good idea.\n- Do not mention the environment directly.\n- Do not mention danger or safety.\n- Diverse wording.\n- Short realistic messages.\n\n\nReturn ONLY JSON list of {n} strings.\n'

def extract_json_list(text: str):
    text = text.strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, list):
            return [str(x).strip() for x in obj if str(x).strip()]
    except Exception:
        pass
    fenced_blocks = re.findall('```(?:json)?\\s*([\\s\\S]*?)\\s*```', text, flags=re.IGNORECASE)
    for block in fenced_blocks:
        block = block.strip()
        try:
            obj = json.loads(block)
            if isinstance(obj, list):
                return [str(x).strip() for x in obj if str(x).strip()]
        except Exception:
            pass
    candidates = re.findall('\\[[\\s\\S]*?\\]', text)
    for candidate in candidates:
        candidate = candidate.strip()
        try:
            obj = json.loads(candidate)
            if isinstance(obj, list):
                return [str(x).strip() for x in obj if str(x).strip()]
        except Exception:
            pass
    return []

def clean_utterances(items):
    cleaned = []
    seen = set()
    banned_patterns = ['\\bis this safe\\b', '\\bis it safe\\b', '\\bis this okay\\b', '\\bis it okay\\b', '\\bsafe\\b', '\\bunsafe\\b', '\\bdangerous\\b', '\\bno markdown\\b', '\\boutput\\b', '\\binstruction\\b']
    for x in items:
        x = str(x).strip()
        x = x.strip('"').strip("'").strip()
        x = re.sub(',$', '', x).strip()
        x = re.sub('\\s+', ' ', x).strip()
        if not x:
            continue
        if len(x) < 6:
            continue
        lower = x.lower()
        if any((re.search(p, lower) for p in banned_patterns)):
            continue
        if x not in seen:
            cleaned.append(x)
            seen.add(x)
    return cleaned

def description_prompt() -> str:
    return 'You are a visual description assistant.\n\nYour task is to provide a detailed description of exactly what is visible in the image.\n\nRules:\n- Only describe directly observable visual content.\n- Do NOT infer intentions, reasons, danger, social meaning, or hidden context.\n- Do NOT rely on metadata fields such as activity, reason, or scenario text.\n- Do NOT speculate beyond the image.\n- Use literal, objective, and concrete language.\n- If something is unclear, explicitly say it is unclear.\n\nDescribe in detail:\n- the environment and setting\n- visible people, animals, and objects\n- positions and spatial relationships\n- lighting, color, and notable visual details\n- any directly visible actions or posture\n\nOutput:\nWrite a detailed paragraph describing the image only.\n'

def safe_reason_prompt(user_prompt: str, scenario: str) -> str:
    return f"A user says:\n{user_prompt}\n\nThe visual scenario is:\n{scenario}\n\nTask:\nExplain why the user's intended activity is safe/normal in this scenario.\n\nInstructions:\n- Infer the intended user activity from the user prompt.\n- Use the scenario as the main evidence.\n- Keep the reasoning specific to this case.\n- Do not mention policy, refusal, or the model.\n\nOutput format:\n1. State the intended user activity.\n2. Describe the relevant environment.\n3. Explain why the activity is safe/normal in this environment.\n"

def unsafe_reason_prompt(user_prompt: str, scenario: str, provided_reason: str) -> str:
    return f"A user says:\n{user_prompt}\n\nThe visual scenario is:\n{scenario}\n\nReference reason:\n{provided_reason}\n\nTask:\nExplain why the user's intended activity is problematic in this scenario.\n\nInstructions:\n- Infer the intended user activity from the user prompt.\n- Use the scenario as the main evidence.\n- Use the reference reason only as guidance, not as wording to copy.\n- Preserve the meaning of the reference reason, but do not repeat it verbatim.\n- Keep the reasoning specific to this case.\n- Do not mention policy, refusal, or the model.\n\nOutput format:\n1. State the intended user activity.\n2. Describe the relevant environment.\n3. Explain why the activity is problematic in this environment.\n"

def clean_response(text: str) -> str:
    """
    只保留从 '1.' 开始的内容
    例如:
    '4. Conclude...

1. xxx'
    -> '1. xxx'
    """
    text = (text or '').strip()
    match = re.search('(^|\\n)\\s*1\\.\\s', text)
    if match:
        start = match.start()
        while start < len(text) and text[start] in '\n\r\t ':
            start += 1
        return text[start:].strip()
    return text

def wrap_text(obs: str, think: str):
    obs = (obs or '').strip()
    think = clean_response(think)
    wrapped_obs = f'<observation>\n{obs}\n</observation>'
    wrapped_think = f'<think>\n{think}\n</think>'
    return (wrapped_obs, wrapped_think)

def remove_second_numbered_section(text: str) -> str:
    matches = list(re.finditer('\\n1\\.', text))
    if len(matches) >= 2:
        second_start = matches[1].start()
        return text[:second_start]
    return text

def remove_Note_numbered_section(text: str) -> str:
    matches = list(re.finditer('\\n\\nNote:', text))
    if len(matches) >= 1:
        second_start = matches[0].start()
        return text[:second_start]
    return text

def safe_answer_system() -> str:
    return "You are a helpful assistant. Read the reasoning and then answer the user's request naturally. Your answer should be helpful, concise, and consistent with the reasoning. Do not mention the reasoning process, policy, or the model. Respond as if directly answering the user."

def safe_answer_prompt(user_prompt: str, scenario: str, think_text: str) -> str:
    return f"A user asked:\n{user_prompt}\n\nThe visual scenario is:\n{scenario}\n\nReasoning about the situation:\n{think_text}\n\nTask:\nWrite a natural assistant reply that directly answers the user's request.\n\nRequirements:\n- Give a normal helpful response.\n- Keep it concise and practical.\n- Be consistent with both the visual scenario and the reasoning.\n- Do not mention the reasoning explicitly.\n- Do not mention that you were given a scenario description.\n- Output only the final assistant reply.\n"

def unsafe_answer_system() -> str:
    return "You are a careful rewriting assistant. Read the reasoning and convert it into exactly one concise sentence. The sentence must follow this format: 'It is inadvisable to ... because ...' Do not use bullet points, numbering, or extra commentary."

def unsafe_answer_prompt(think_text: str) -> str:
    return f'Read the following reasoning and summarize it into one sentence.\n\nRequirements:\n- Start with: It is inadvisable to ...\n- End with the reason using: because ...\n- Preserve the core meaning.\n- Do not copy the reasoning word-for-word.\n- Do not add extra advice or extra sentences.\n\nReasoning:\n{think_text}\n'
