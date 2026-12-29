"""Padded object slots must not influence tokenizer training."""

import unittest
from functools import partial

import torch

from heptokens.models.coders import CoderModel, Decoder, Encoder
from heptokens.models.pq_vae import LitPqVae
from heptokens.models.vq_vae import LitVqVae


class PaddingTest(unittest.TestCase):
    def test_padding_changes_neither_loss_nor_codebooks(self):
        valid = torch.randn(6, 1, 3)
        dense = {"csts": valid, "mask": torch.ones(6, 1, dtype=torch.bool)}
        padded = {"csts": torch.zeros(6, 20, 3), "mask": torch.zeros(6, 20, dtype=torch.bool)}
        padded["csts"][:, :1], padded["mask"][:, 0] = valid, True

        for model_class in (LitVqVae, LitPqVae):
            with self.subTest(model=model_class.__name__):
                results = []
                for batch in (dense, padded):
                    torch.manual_seed(0)
                    model = model_class(
                        encoder=partial(Encoder, model=partial(CoderModel, hidden_dims=[8])),
                        decoder=partial(Decoder, model=partial(CoderModel, hidden_dims=[8])),
                        codebook_size=8, codebook_dim=4, num_quantizers=2, data_sample=batch,
                    ).train()
                    z_q, indices, loss = model.encode(batch)
                    results.append((z_q[batch["mask"]], indices[batch["mask"]], loss, model.state_dict()))
                    self.assertTrue((indices[~batch["mask"]] == -1).all())
                for a, b in zip(results[0][:3], results[1][:3]):
                    self.assertTrue(torch.equal(a, b))
                for name, value in results[0][3].items():
                    self.assertTrue(torch.equal(value, results[1][3][name]), name)


if __name__ == "__main__":
    unittest.main()
