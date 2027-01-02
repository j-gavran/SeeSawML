# Tokenized Particle Transformer

TokParT, the Tokenized Particle Transformer, is a [Particle Transformer](particle_transformer.md) that reads an event as
a language model reads a sentence. A language model picks its words from a fixed vocabulary. TokParT does the same with
numbers: every feature is cut into bins, and a value becomes the number of its bin, a token.

Only this embedding differs. The order of the objects, their pair bias, the encoder, the CLS token and the task heads
are those of the Particle Transformer.

## Values as tokens

The [`tokens`](../config/tokenized_particle_transformer.md#backbonetokens) block of the config lists the features of
every kind of object, for example:

- leptons: $p_T$, $\eta$, $\phi$
- jets: flavour tag, $p_T$, $\eta$, $\phi$, $m$
- missing momentum: $p_T$, $\phi$

It can also be a single jet, with its own features and those of its particles.

`seesawml codebook` fits the bins on the training events. With `alpha: 1`, every bin of a feature holds the same number
of values. A smaller `alpha` makes the bins wider in the bulk and narrower in the tails, so the tails do not fall into a
few huge bins. A feature that takes a few values, such as the flavour tag, has one token per value instead. One more
token stands for a value that is not known.

All sources share one codebook, so a token means the same in each of them.

## From tokens to the encoder

Every token has a learned vector. An object starts as the sum of the vectors of its tokens, for example those for the
flavour tag, $p_T$, $\eta$, $\phi$ and $m$ of a jet.

- **Exact values:** a bin rounds its values. A small network therefore also reads where each value lies among the bins
  of its feature, and adds a vector for it.
- **Mixed features:** in a sum, the features of an object lie side by side. With
  [`object_blocks`](../config/tokenized_particle_transformer.md#backbone), a few residual blocks combine them before the
  first attention layer, for example $p_T$ and $\phi$ into the components of the momentum.
