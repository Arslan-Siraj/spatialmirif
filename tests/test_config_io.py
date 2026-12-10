"""Synthetic tests for the shared JSON/JSONC configuration reader."""
import json

import pytest

from spatialmirif.workflows.config_io import load_config, strip_jsonc_comments


def test_plain_json_and_annotated_jsonc_match(tmp_path):
    expected = {'sample_name': 'example', 'paths': {'output_dir': './results'},
                'parameters': {'lam': 100000, 'p': 0.01, 'enabled': True}}
    plain = tmp_path / 'config.json'
    plain.write_text(json.dumps(expected), encoding='utf-8')
    annotated = tmp_path / 'config.jsonc'
    annotated.write_text('''{
      // Section ID
      "sample_name": "example",
      "paths": {"output_dir": "./results"}, /* output folder */
      "parameters": {"lam": 100000, // baseline smoothness
                     "p": 0.01, "enabled": true}
    } // final comment''', encoding='utf-8')
    assert load_config(plain) == load_config(annotated) == expected


def test_comment_markers_and_escapes_inside_strings(tmp_path):
    expected = {'url': 'https://example.test/a//b', 'path': r'C:\data\file.json',
                'literal': '/* not a comment */', 'quoted': '"//text', 'backslash': '\\'}
    path = tmp_path / 'config.jsonc'
    path.write_text('// Header\n' + json.dumps(expected), encoding='utf-8')
    assert load_config(path) == expected


def test_comments_preserve_positions():
    text = '{/* one\n two */"a": 1, // line comment\n"b": true}'
    stripped = strip_jsonc_comments(text)
    assert len(stripped) == len(text)
    assert stripped.count('\n') == text.count('\n')
    assert json.loads(stripped) == {'a': 1, 'b': True}


@pytest.mark.parametrize('content', ['{"a": 1,}', '{"a": 1/*x*/2}',
                                    '{"a": /* unclosed', '{a: 1}', "{'a': 1}"])
def test_invalid_jsonc_rejected(tmp_path, content):
    path = tmp_path / 'bad.jsonc'
    path.write_text(content, encoding='utf-8')
    with pytest.raises(json.JSONDecodeError):
        load_config(path)


def test_standard_json_does_not_accept_comments(tmp_path):
    path = tmp_path / 'config.json'
    path.write_text('// comment\n{}', encoding='utf-8')
    with pytest.raises(json.JSONDecodeError):
        load_config(path)


def test_non_object_and_extension_rejected(tmp_path):
    path = tmp_path / 'config.jsonc'
    path.write_text('[]', encoding='utf-8')
    with pytest.raises(ValueError, match='object'):
        load_config(path)
    with pytest.raises(ValueError, match='jsonc'):
        load_config(tmp_path / 'config.yaml')


def test_utf8_bom(tmp_path):
    path = tmp_path / 'config.JSONC'
    path.write_text('// µm\n{"sample_name": "é"}', encoding='utf-8-sig')
    assert load_config(path) == {'sample_name': 'é'}
