# ART

ART, the autoregressive relational transformer, is a [Particle Transformer](particle_transformer.md) that reads an
event as a language model reads a sentence. A language model picks its words from a fixed vocabulary. ART does the same
with numbers: every feature is cut into bins, and a value becomes the number of its bin, a token.

Only this embedding differs. The pair bias of the objects, the encoder, the CLS token and the task heads are those of
the Particle Transformer.

## Events as tokens

The [`tokens`](../config/art.md#backbonetokens) block of the config sets what an event holds and in which order, for
example:

1. the process, which is hidden, since it is the answer
2. the number of jets
3. the leptons: type, pT, eta, phi
4. the jets, ordered by pT: flavour tag, pT, eta, phi, mass
5. the missing momentum: pT, phi

`seesawml codebook` fits the bins on the training events. Compared with bins that hold equal numbers of events, they
are wider in the bulk and narrower in the tails, so the tails do not fall into a few huge bins.

Before that, every event is rotated, and flipped if needed, so that the leading lepton sits at $\phi = 0$ with
$\eta \geq 0$. Nothing in the physics depends on this orientation, so the model does not have to learn it.

All sources share one codebook, so a token means the same in each of them.

## From tokens to the encoder

Every object is one position of the encoder, and so are the process and the number of jets. A position starts as the sum
of the learned vectors of its tokens, for example the vectors for the flavour tag, pT, eta, phi and mass of a jet.

- **Exact values:** a bin rounds its values. A small network therefore also reads where each value lies among the bins
  of its feature, and adds a vector for it.
- **Mixed features:** in a sum, the features of an object lie side by side. With
  [`object_blocks`](../config/art.md#backbone), a few residual blocks combine them before the first attention layer, for
  example pT and phi into the components of the momentum.

Every object then gets the [pair bias](../config/particle_transformer.md#backboneparticle_attention) of its particle. It
comes from the fields of the dataset, not from the tokens.
