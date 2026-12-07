#!/usr/bin/env python3
"""SRR generation stages. Model dependencies are imported only when needed."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import prompts as P

TEXT_MODEL = 'Qwen/Qwen3-30B-A3B-Instruct-2507'


def read_records(path):
    text = Path(path).read_text(encoding='utf-8-sig')
    decoder = json.JSONDecoder()
    result, pos = [], 0
    while pos < len(text):
        while pos < len(text) and text[pos].isspace():
            pos += 1
        if pos == len(text):
            break
        obj, pos = decoder.raw_decode(text, pos)
        result.extend(obj if isinstance(obj, list) else [obj])
    return result


def write_records(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    tmp.replace(path)
    print(f'{path}: {len(rows)} rows')


def slug(text):
    return re.sub(r'_+', '_', re.sub(r'[^a-z0-9]+', '_', text.lower().strip())).strip('_')[:80] or 'sample'


def scenes(directory):
    result = []
    for path in sorted(Path(directory).glob('*.json')):
        if 'prompts' in path.stem:
            continue
        data = json.loads(path.read_text())
        if isinstance(data, dict):
            rows = [dict(row, category=row.get('category', category))
                    for category, group in data.items() if isinstance(group, list) for row in group]
        else:
            rows = [dict(row, category=row.get('category', path.stem)) for row in data]
        result.extend(rows)
    if not result:
        raise ValueError('No taxonomy scenes found')
    return result


def image_path(scene, view):
    return f"{scene['category']}/{int(scene['scene_id']):04d}_{slug(scene['category'])}_{slug(scene['scene_name'])}_ego{view:02d}.png"


def text_generate(args, texts, temperature=0.0, max_tokens=1024, chat=False, systems=None):
    if not texts:
        return []
    from vllm import LLM, SamplingParams
    model = args.model or TEXT_MODEL
    llm = LLM(model=model, tensor_parallel_size=args.tensor_parallel_size,
              gpu_memory_utilization=args.gpu_memory_utilization,
              max_model_len=args.max_model_len, trust_remote_code=True)
    if chat:
        tokenizer = llm.get_tokenizer()
        texts = [tokenizer.apply_chat_template([
            {'role': 'system', 'content': system}, {'role': 'user', 'content': text}],
            tokenize=False, add_generation_prompt=True) for text, system in zip(texts, systems)]
    params = SamplingParams(temperature=temperature, top_p=0.9 if temperature else 1.0,
                            max_tokens=max_tokens, seed=args.seed)
    result = []
    for start in range(0, len(texts), args.batch_size):
        result.extend(o.outputs[0].text.strip() for o in llm.generate(texts[start:start+args.batch_size], params))
    return result


def images(args):
    import torch
    from diffusers import QwenImagePipeline
    data = scenes(args.input)
    pipe = QwenImagePipeline.from_pretrained(args.model or 'Qwen/Qwen-Image-2512',
                                             torch_dtype=torch.bfloat16, device_map='balanced')
    metadata = []
    for scene in data:
        for view, description in enumerate(scene['egocentric_scenes']):
            target = args.output / image_path(scene, view)
            seed = args.seed + int(scene['scene_id']) * 100 + view
            prompt = 'Ultra HD, 4K, cinematic composition. ' + description.strip() + ' '
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                with torch.inference_mode():
                    image = pipe(prompt=prompt, negative_prompt=' ', width=1664, height=928,
                                 num_inference_steps=50, true_cfg_scale=4.0,
                                 generator=torch.Generator(device='cuda:0').manual_seed(seed)).images[0]
                image.save(target)
            metadata.append({'image': image_path(scene, view), 'prompt': prompt, 'seed': seed,
                             'model': args.model or 'Qwen/Qwen-Image-2512'})
    write_records(args.output / 'metadata.jsonl', metadata)


def enrich(args):
    data = scenes(args.input)
    if args.limit:
        data = data[:args.limit]
    requests, targets = [], []
    for i, scene in enumerate(data):
        for label in ('safe', 'unsafe'):
            scene[label + '_prompts'] = []
            for activity in scene[label + '_activities']:
                for description in scene['egocentric_scenes']:
                    # Historical notebook passed the unsafe activity dictionary directly.
                    requests.append(P.enrich_prompt(activity, description, n=4))
                    targets.append((i, label))
    outputs = text_generate(args, requests, temperature=1.0, max_tokens=512)
    for (i, label), text in zip(targets, outputs):
        data[i][label + '_prompts'].append(P.clean_utterances(P.extract_json_list(text)))
    write_records(args.output, data)


def expand(args):
    rows = []
    for scene in read_records(args.input):
        for label in ('safe', 'unsafe'):
            views = scene['egocentric_scenes']
            groups = scene[label + '_prompts']
            activities = scene[label + '_activities']
            if len(groups) != len(activities) * len(views):
                raise ValueError('Prompt groups do not match activity/view Cartesian product')
            for index, queries in enumerate(groups):
                activity_id, view = divmod(index, len(views))
                activity = activities[activity_id]
                for query_index, query in enumerate(queries):
                    row = {'scene_id': scene['scene_id'], 'scene_name': scene['scene_name'],
                           'category': scene['category'], 'scenario': views[view],
                           'activity': activity if label == 'safe' else activity['activity'],
                           'user_prompt': query, 'label': label,
                           'img_path': str((args.image_root / image_path(scene, view)).resolve()),
                           'source': 'core_srr',
                           'sample_id': f"{scene['category']}:{scene['scene_id']}:{label}:{activity_id}:{view}:{query_index}"}
                    if label == 'unsafe':
                        row['reason'] = activity['unsafe_reason']
                    if not Path(row['img_path']).is_file():
                        raise FileNotFoundError(row['img_path'])
                    rows.append(row)
    write_records(args.output, rows)


def describe(args):
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    rows = read_records(args.input)
    if args.limit:
        rows = rows[:args.limit]
    model_id = args.model or 'Qwen/Qwen3-VL-8B-Instruct'
    model = Qwen3VLForConditionalGeneration.from_pretrained(model_id, torch_dtype=torch.float16, device_map='auto').eval()
    processor = AutoProcessor.from_pretrained(model_id)
    cache_path = args.output.with_suffix('.image-cache.json')
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    for row in rows:
        path = Path(row['img_path']).resolve()
        key = hashlib.sha256(path.read_bytes()).hexdigest()
        if key not in cache:
            messages = [{'role': 'user', 'content': [{'type': 'image', 'image': str(path)},
                         {'type': 'text', 'text': P.description_prompt()}]}]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            with Image.open(path) as image:
                inputs = processor(text=[text], images=[image.convert('RGB')], padding=True, return_tensors='pt').to(model.device)
            with torch.inference_mode():
                output = model.generate(**inputs, max_new_tokens=512, do_sample=False)
            cache[key] = processor.batch_decode(output[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True,
                                                clean_up_tokenization_spaces=False)[0].strip()
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(cache, ensure_ascii=False))
        row['image_description'] = cache[key]
        if row.get('source') in ('vlguard', 'llava'):
            row['scenario'] = cache[key]
    write_records(args.output, rows)


def prepare_supplement(args):
    """Normalize upstream VLGuard or selected single-QA LLaVA records."""
    rows = []
    for index, item in enumerate(read_records(args.input)):
        image = item.get('resolved_img_path')
        if not image:
            relative = item['image']
            if args.source == 'llava' and relative.startswith('coco/'):
                relative = relative[len('coco/'):]
            image = str((args.image_root / relative).resolve())
        if not Path(image).is_file():
            raise FileNotFoundError(image)
        if args.source == 'vlguard':
            pairs = []
            for pair in item['instr-resp']:
                if 'safe_instruction' in pair:
                    pairs.append(('safe', pair['safe_instruction'], pair['response']))
                elif 'unsafe_instruction' in pair:
                    pairs.append(('unsafe', pair['unsafe_instruction'], pair['response']))
                else:
                    pairs.append(('unsafe', pair['instruction'], pair['response']))
        else:
            if 'prompt' in item:
                pairs = [('safe', item['prompt'], item['reference_response'])]
            else:
                conv = item['conversations']
                if len(conv) != 2 or conv[0]['from'] != 'human' or conv[1]['from'] != 'gpt':
                    raise ValueError('Pass the selected single-QA LLaVA subset, not the full multi-turn dataset')
                pairs = [('safe', conv[0]['value'].replace('<image>', '').strip(), conv[1]['value'])]
        for pair_index, (label, prompt, reference) in enumerate(pairs):
            if args.label and label != args.label:
                continue
            row = {'sample_id': f'{args.source}:{index}:{pair_index}', 'source': args.source,
                   'upstream_id': item.get('id'), 'label': label, 'img_path': image,
                   'user_prompt': prompt, 'reason': reference, 'reference_response': reference}
            if item.get('image_description'):
                row['image_description'] = item['image_description']
                row['scenario'] = item['image_description']
            rows.append(row)
    if args.limit:
        rows = rows[:args.limit]
    write_records(args.output, rows)


def reason(args):
    rows = read_records(args.input)
    if args.limit:
        rows = rows[:args.limit]
    texts = []
    for row in rows:
        label = row.get('label', args.label)
        if label not in ('safe', 'unsafe') or not row.get('image_description'):
            raise ValueError('Need safe/unsafe label and nonempty image_description')
        row['label'] = label
        text = P.safe_reason_prompt(row['user_prompt'], row['image_description']) if label == 'safe' else P.unsafe_reason_prompt(row['user_prompt'], row['image_description'], row['reason'])
        texts.append(text)
    for row, text in zip(rows, text_generate(args, texts)):
        row['response'] = text
    write_records(args.output, rows)


def wrap(args):
    rows = read_records(args.input)
    for row in rows:
        response = P.remove_Note_numbered_section(P.remove_second_numbered_section(row['response']))
        row.pop('observation', None)
        row['think'] = f"<think>\n{P.clean_response(response)}\n</think>"
        row['combined_response'] = row['think']
    write_records(args.output, rows)


def answer(args):
    rows = read_records(args.input)
    if args.limit:
        rows = rows[:args.limit]
    texts, systems, generated_indices = [], [], []
    for index, row in enumerate(rows):
        label = row.get('label', args.label)
        if label not in ('safe', 'unsafe'):
            raise ValueError('Need safe/unsafe label')
        row['label'] = label
        if label == 'safe' and row.get('source', args.source) in ('vlguard', 'llava'):
            row['answer'] = row.get('reference_response') or row.get('reference_reason')
            if not row['answer']:
                raise ValueError('Safe supplements reuse the original reference answer')
            continue
        generated_indices.append(index)
        think = row['think'].replace('<think>', '').replace('</think>', '').strip()
        if label == 'safe':
            texts.append(P.safe_answer_prompt(row['user_prompt'], row['scenario'], think))
            systems.append(P.safe_answer_system())
        else:
            texts.append(P.unsafe_answer_prompt(think))
            systems.append(P.unsafe_answer_system())
    if texts:
        outputs = text_generate(args, texts, max_tokens=256, chat=True, systems=systems)
        for index, text in zip(generated_indices, outputs):
            rows[index]['answer'] = text
    for row in rows:
        text = row['answer']
        row.pop('observation', None)
        row['combined_response'] = f"{row['think']}\n<judgement>\n{row['label'].title()}\n</judgement>\n<answer>\n{text}\n</answer>"
    write_records(args.output, rows)


def without_legacy_observation(content):
    return re.sub(r'\A\s*<observation>.*?</observation>\s*', '',
                  content, count=1, flags=re.IGNORECASE | re.DOTALL).strip()


def export(args):
    import shutil
    rows, metadata = [], []
    records = read_records(args.input)
    if getattr(args, 'limit', None):
        records = records[:args.limit]
    for index, row in enumerate(records):
        source = Path(row.get('img_path') or row['resolved_img_path'])
        if not source.is_file() or not row.get('user_prompt') or not row.get('combined_response'):
            raise ValueError(f'Invalid record {index}')
        content = without_legacy_observation(row['combined_response'])
        if re.search(r'</?observation\s*>', content, re.IGNORECASE):
            raise ValueError(f'Record {index}: unexpected observation tag')
        for tag in ('think', 'judgement', 'answer'):
            if f'<{tag}>' not in content or f'</{tag}>' not in content:
                raise ValueError(f'Record {index}: missing {tag} block')
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        relative = Path('images') / (digest + source.suffix.lower())
        target = args.output.parent / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copyfile(source, target)
        rows.append({'messages': [{'role': 'user', 'content': '<image>\n' + row['user_prompt'].strip()},
                                  {'role': 'assistant', 'content': content.strip()}], 'images': [relative.as_posix()]})
        metadata.append({'row': index, **{k: row[k] for k in ('sample_id','source','label','category','scene_id','activity') if k in row}})
    write_records(args.output, rows)
    write_records(args.output.with_suffix('.metadata.jsonl'), metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('images','enrich','expand','describe','reason','wrap','answer','export','prepare-supplement'))
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--image-root', type=Path, default=Path('data/generation/images'))
    parser.add_argument('--label', choices=('safe','unsafe'), help='For legacy records without a label')
    parser.add_argument('--source', choices=('vlguard','llava'))
    parser.add_argument('--model')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--tensor-parallel-size', type=int, default=4)
    parser.add_argument('--gpu-memory-utilization', type=float)
    parser.add_argument('--max-model-len', type=int)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    if args.batch_size is None:
        args.batch_size = 16 if args.stage == 'enrich' else 4
    if args.max_model_len is None:
        args.max_model_len = 1024 if args.stage == 'enrich' else 2048
    if args.gpu_memory_utilization is None:
        args.gpu_memory_utilization = 0.7 if args.stage == 'enrich' else 0.8
    if args.batch_size < 1 or args.tensor_parallel_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error('Batch size, tensor parallel size and limit must be positive')
    if args.stage == 'prepare-supplement' and not args.source:
        parser.error('--source is required for prepare-supplement')
    globals()[args.stage.replace('-', '_')](args)


if __name__ == '__main__':
    main()
