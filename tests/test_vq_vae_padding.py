"""Test that empty (padded) slots do not influence the training of a tokenizer.

The idea: take the same 6 objects and store them in two ways.

    dense:   1 slot per event, no padding           [x]
    padded:  20 slots per event, 19 of them empty   [x, 0, 0, ..., 0]

The real content is identical, so the tokens, the loss and the updated codebooks must be
identical too. Before the fix in LitVqVae._quantize they were not.

Run with:  python -m unittest tests.test_vq_vae_padding
"""

import unittest
from functools import partial

import torch

from heptokens.models.coders import CoderModel, Decoder, Encoder
from heptokens.models.pq_vae import LitPqVae
from heptokens.models.vq_vae import LitVqVae


class PaddingTest(unittest.TestCase):
    def test_padding_changes_neither_loss_nor_codebooks(self):
        # --- Two versions of the same data ------------------------------------------------
        # 6 events, 1 object each, 3 features per object.
        valid = torch.randn(6, 1, 3)
        dense = {"csts": valid, "mask": torch.ones(6, 1, dtype=torch.bool)}

        # Start from 20 empty slots per event, then put the real object in the first one.
        padded = {"csts": torch.zeros(6, 20, 3), "mask": torch.zeros(6, 20, dtype=torch.bool)}
        padded["csts"][:, :1], padded["mask"][:, 0] = valid, True

        # --- Test both tokenizers that share this code ------------------------------------
        for model_class in (LitVqVae, LitPqVae):
            with self.subTest(model=model_class.__name__):
                results = []
                for batch in (dense, padded):
                    # The same seed gives both models the same starting weights.
                    torch.manual_seed(0)

                    # partial(...) stores some arguments now; the model adds the rest later.
                    # .train() switches on training mode, in which the codebooks are updated.
                    model = model_class(
                        encoder=partial(Encoder, model=partial(CoderModel, hidden_dims=[8])),
                        decoder=partial(Decoder, model=partial(CoderModel, hidden_dims=[8])),
                        codebook_size=8, codebook_dim=4, num_quantizers=2, data_sample=batch,
                    ).train()

                    # encode() also updates the codebooks. state_dict() holds them afterwards,
                    # together with all the weights.
                    z_q, indices, loss = model.encode(batch)
                    results.append((z_q[batch["mask"]], indices[batch["mask"]], loss, model.state_dict()))

                    # Empty slots must be marked with -1, meaning "no token here".
                    self.assertTrue((indices[~batch["mask"]] == -1).all())

                # --- The two results must be exactly equal --------------------------------
                # results[0] is dense, results[1] is padded.
                # First the quantized vectors, the codes and the loss ...
                for a, b in zip(results[0][:3], results[1][:3]):
                    self.assertTrue(torch.equal(a, b))

                # ... then every weight and codebook. The name shows which one failed.
                for name, value in results[0][3].items():
                    self.assertTrue(torch.equal(value, results[1][3][name]), name)


if __name__ == "__main__":
    unittest.main()
