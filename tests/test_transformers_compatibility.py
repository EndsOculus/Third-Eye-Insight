"""Offline CPU integration check for the locked optional embedding stack."""
import numpy as np
import pandas as pd


def test_local_embedding_and_cache(tmp_path, monkeypatch):
    import torch
    from transformers import BertConfig, BertModel, PreTrainedTokenizerFast
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    import embedding_cache

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    model_dir = tmp_path / "tiny-bert"
    model_dir.mkdir()
    vocab = {word: i for i, word in enumerate(
        ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", "world", "test"]
    )}
    backend = Tokenizer(models.WordPiece(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    backend.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", 2), ("[SEP]", 3)],
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]",
        cls_token="[CLS]", sep_token="[SEP]", mask_token="[MASK]",
        model_max_length=32,
    )
    tokenizer.save_pretrained(str(model_dir))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        BertModel(BertConfig(
            vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1,
            num_attention_heads=2, intermediate_size=32,
            max_position_embeddings=32,
        )).save_pretrained(str(model_dir))

    monkeypatch.setattr(embedding_cache, "EMBEDDING_CACHE_DIR", str(tmp_path / "cache"))
    frame = pd.DataFrame({"content": ["hello world", "test", "hello world"]})
    model_name = str(model_dir)
    cold = embedding_cache.attach_text_embeddings(frame, model_name=model_name, device="cpu")
    vectors = np.stack(cold["text_embedding"])
    assert vectors.shape == (3, 16)
    assert np.isfinite(vectors).all()
    np.testing.assert_array_equal(vectors[0], vectors[2])

    def forbid_reload(*args, **kwargs):
        raise AssertionError("warm cache must not reload an embedding model")

    monkeypatch.setattr(embedding_cache, "load_sentence_transformer", forbid_reload)
    warm = embedding_cache.attach_text_embeddings(frame, model_name=model_name, device="cpu")
    np.testing.assert_array_equal(vectors, np.stack(warm["text_embedding"]))
