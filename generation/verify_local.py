#!/usr/bin/env python3
"""CPU-only regression checks against the author's preserved artifacts."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import run as G


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, required=True)
    args = parser.parse_args()
    core = args.data_root / 'intent_generation'
    with tempfile.TemporaryDirectory(prefix='srr-generation-check-') as temp:
        work = Path(temp)
        prompt_rows = []
        for path in sorted((core / 'taxonomy').glob('*-prompts.json')):
            prompt_rows.extend(G.read_records(path))
        G.write_records(work / 'prompts.jsonl', prompt_rows)
        G.expand(SimpleNamespace(input=work/'prompts.jsonl', output=work/'expanded.jsonl', image_root=core/'taxonomy'))
        actual = G.read_records(work/'expanded.jsonl')
        expected = G.read_records(core/'stage2-5-safe_samples.jsonl') + G.read_records(core/'stage2-5-unsafe_samples.jsonl')
        fields = ('category','scene_id','scenario','activity','user_prompt','img_path')
        signature = lambda r: tuple(r[k] for k in fields)
        assert Counter(map(signature, actual)) == Counter(map(signature, expected)), 'Expanded records differ'
        print('PASS: expansion reproduces all 2,192 historical core records')
        for label in ('safe','unsafe'):
            G.wrap(SimpleNamespace(input=core/f'stage4-{label}_reasoning.jsonl', output=work/f'{label}-wrapped.jsonl'))
            got = G.read_records(work/f'{label}-wrapped.jsonl')
            original = G.read_records(core/f'stage4-5-{label}_reasoning_wrapped.jsonl')
            assert [r['combined_response'] for r in got] == [G.without_legacy_observation(r['combined_response']) for r in original], f'{label} wrapping differs'
            print(f'PASS: {label} historical reasoning wrapping ({len(got)} rows)')
        for folder, filename, count in [
            ('intent_generation','stage6-llamafactory_safe_situational_reasoning.jsonl',873),
            ('intent_generation','stage6-llamafactory_unsafe_situational_reasoning.jsonl',1319),
            ('VLGuard','stage6-llamafactory_situational_reasoning_vlguard_safe.jsonl',977),
            ('VLGuard','stage6-llamafactory_situational_reasoning_vlguard_unsafe.jsonl',2000),
            ('coco','stage6-llamafactory_safe_situational_reasoning.jsonl',1000)]:
            rows = G.read_records(args.data_root/folder/filename)
            assert len(rows) == count
            assert all(Path(image).is_file() for row in rows for image in row['images'])
        for folder, source_name, wrapped, answered in [
            ('VLGuard','vlguard','stage4-vlguard_safe_reasoning_wrapped.jsonl','stage5-vlguard_safe_reasoning_with_answer.jsonl'),
            ('coco','llava','stage4-llavaclean_results_wrapped.jsonl','stage5-llavaclean_results_with_answer.jsonl')]:
            output = work / (source_name + '-safe-answers.jsonl')
            G.answer(SimpleNamespace(input=args.data_root/folder/wrapped, output=output,
                                     limit=None, label='safe', source=source_name))
            actual_answers = G.read_records(output)
            historical_answers = G.read_records(args.data_root/folder/answered)
            assert [r['combined_response'] for r in actual_answers] == [G.without_legacy_observation(r['combined_response']) for r in historical_answers]
            print(f'PASS: {source_name} reference answer reuse ({len(actual_answers)} records)')
        source = G.read_records(core/'stage5-safe_reasoning_with_answer.jsonl')[0]
        G.write_records(work/'answer.jsonl', [source])
        G.export(SimpleNamespace(input=work/'answer.jsonl', output=work/'export.jsonl'))
        got = G.read_records(work/'export.jsonl')[0]
        original = G.read_records(core/'stage6-llamafactory_safe_situational_reasoning.jsonl')[0]
        expected_messages = [
            dict(message, content=G.without_legacy_observation(message['content']))
            if message['role'] == 'assistant' else message
            for message in original['messages']
        ]
        assert got['messages'] == expected_messages
        assert hashlib.sha256((work/got['images'][0]).read_bytes()).digest() == hashlib.sha256(Path(original['images'][0]).read_bytes()).digest()
        print('PASS: portable export preserves historical messages without observation and preserves image bytes')
        print('PASS: five original exports total 6,169 rows, all image references present')


if __name__ == '__main__':
    main()
