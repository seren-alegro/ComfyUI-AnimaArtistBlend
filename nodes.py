"""
Anima Artist Blend — hidden-state blending for Qwen3 0.6B text encoder.

Problem
-------
Putting several artist tags into one prompt string does not blend them:
the tags compete inside a single encoding pass and one artist wins.
This is worse with a small causal-LM encoder such as Qwen3 0.6B
(the Anima text encoder): later tokens can see earlier ones but not the
reverse, so the "mix" degenerates into an order fight, and training
captions almost never contained more than one artist tag anyway.

Approach (v0.1)
---------------
Never put two artist tags in the same encoding pass.

* ``pooled_token`` mode (default, the experiment):
  Encode ``base_prompt`` alone and ``base_prompt + artist_i`` for each
  artist separately. Because Qwen is causal, the hidden states of the
  shared base prefix are (up to padding) identical across passes, so the
  base part is taken once. Each artist's trailing token span is mean
  pooled into a single vector, the vectors are blended with sharpened
  normalised weights, the norm is restored, and the result is appended
  to the base sequence as ONE virtual artist token. Downstream there is
  nothing left to compete.

  ``deviation_gain`` (v0.2): pooled artist vectors share a large common
  component (roughly "an artist tag is here"), while each artist's own
  signature lives in the small deviation from the cross-artist mean.
  Before blending, each vector's deviation from that mean is multiplied
  by this gain, so swapping or re-weighting artists actually moves the
  result. 1.0 reproduces the v0.1 behaviour. Pod tests (2026-11-05)
  showed nardack<->fuzichoco swaps were nearly invisible at gain 1.

* ``full_average`` mode (baseline for A/B testing):
  Encode each ``base_prompt + artist_i`` and take a norm-restored
  weighted average of the whole sequences (zero-padded to the longest).
  This is the classic conditioning-average behaviour, kept so the test
  can compare the two strategies with the same seed.

* ``per_artist_tokens`` mode (v0.3):
  Pod tests showed the single blended token carries a healthy artist
  deviation (~20% of the shared component, gain 3 included) yet barely
  moves the image: one token appended after a ~115-token base sequence
  gets too little cross-attention. This mode therefore appends ONE
  virtual token PER artist instead of blending them into one. Each
  token is that artist's deviation-amplified pooled vector, scaled by
  its relative weight (the strongest artist keeps its natural norm),
  so the DiT can attend to each artist separately.

* ``extract_mode`` (v0.4): how each artist vector is obtained.
  ``contextual`` encodes ``base + artist`` and pools the trailing span:
  that vector is mostly a summary of the whole prompt (the artist is
  only ~20% of it, measured on the pod), so even several such tokens
  repeat the same summary and the image barely moves. ``isolated``
  encodes the artist tag ALONE and pools its whole sequence, so the
  vector is dominated by the artist itself. The deviation percentage
  printed in the log is the check: it should jump well above ~20%.
  (Pod result: 35.0% — purer, yet the image still barely moved, while
  ``full_average`` visibly shifted the whole tone. Fabricated vectors
  appended to the sequence appear to be out-of-format for the DiT.)

* ``adapter_delta`` mode (v0.5): follows the Adapter Mixer approach
  published by An1X3R's Anima-Artist-Mixer (formula as described in
  its README; this is an independent implementation, no code copied).
  Each artist is encoded as a PREFIX (``artist + base``), so every base
  row is read under that artist's context. The per-row artist mean
  minus the base encoding is the delta; only its component
  PERPENDICULAR to the base row is added back, scaled by ``strength``:
  ``mixed = base + strength * perp(mean_i(artist_i) - base, base)``.
  The sequence keeps the base length — nothing is pooled and no
  virtual token is appended, so the result stays in the exact format
  the DiT was trained to read.

Assumptions to verify on a real install (private test):
* ``clip.encode_from_tokens_scheduled(clip.tokenize(text))`` returns
  ``[[tensor, dict], ...]`` as in stock CLIPTextEncode.
* The artist span is ``tensor[:, base_len:, :]`` where ``base_len`` is
  the token length of the base prompt encoded alone. Tokenisers that
  append EOS may include it in the span; its hidden state summarises
  the sequence, which is acceptable for a pooled style vector, but the
  printed span sizes should be checked on the first run.
"""

import torch

MAX_ARTISTS = 8


def sharpened_weights(raw_weights, sharpen):
    """Apply the sharpening exponent and normalise to sum 1.

    Pure python (no torch) so the weight maths can be unit tested
    outside ComfyUI. ``sharpen`` > 1 makes strong artists stronger and
    weak ones weaker, countering the "average grey style" collapse when
    many (5+) artists are blended at once.
    """
    powered = [max(float(w), 0.0) ** float(sharpen) for w in raw_weights]
    total = sum(powered)
    if total <= 0:
        return [1.0 / len(powered)] * len(powered) if powered else []
    return [w / total for w in powered]


def _encode(clip, text):
    """Encode one string and return (tensor, extra_dict) of entry 0."""
    tokens = clip.tokenize(text)
    conditioning = clip.encode_from_tokens_scheduled(tokens)
    tensor, extra = conditioning[0]
    return tensor, dict(extra) if extra else {}


def _renormalise(blended, target_norm):
    """Rescale the last-dim norm of ``blended`` to ``target_norm``."""
    norm = blended.norm(dim=-1, keepdim=True)
    scale = torch.where(norm > 0, target_norm / torch.clamp(norm, min=1e-12),
                          torch.ones_like(norm))
    return blended * scale


def _blend_vectors(vectors, weights):
    """Weighted blend of same-shaped vectors with norm restoration.

    vectors: list of tensors [1, 1, D] (or [1, D] for pooled outputs)
    weights: normalised weights (sum 1)
    Returns a tensor of the same shape whose last-dim norm is the
    weighted average of the input norms, so the blend does not fade.
    """
    blended = None
    target_norm = None
    for vec, w in zip(vectors, weights):
        term = vec * float(w)
        blended = term if blended is None else blended + term
        n = vec.norm(dim=-1, keepdim=True) * float(w)
        target_norm = n if target_norm is None else target_norm + n
    return _renormalise(blended, target_norm)


def _blend_pooled(extras, weights):
    """Blend 'pooled_output' across encoding results when present.

    An encoder with no pooled output (Anima's Qwen3 TE on ComfyUI 0.44)
    still carries the key with a None value, so None counts as absent.
    """
    vecs = [e["pooled_output"] for e in extras
            if e.get("pooled_output") is not None]
    if not vecs or len(vecs) != len(extras):
        return None
    # pooled outputs may be [1, D]; give _blend_vectors a 3D view.
    shaped = [v.unsqueeze(1) if v.dim() == 2 else v for v in vecs]
    blended = _blend_vectors(shaped, weights)
    return blended[:, 0] if vecs[0].dim() == 2 else blended


class AnimaArtistHiddenBlend:
    """Blend 1..8 artist tags in Qwen hidden-state space (Anima)."""

    @classmethod
    def INPUT_TYPES(cls):
        required = {
            "clip": ("CLIP",),
            "base_prompt": ("STRING", {"multiline": True, "default": ""}),
            "blend_mode": (["pooled_token", "full_average",
                            "per_artist_tokens", "adapter_delta"],),
            "sharpen": ("FLOAT", {"default": 1.0, "min": 0.5, "max": 3.0,
                                  "step": 0.1}),
            "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0,
                                   "step": 0.05}),
        }
        for i in range(1, MAX_ARTISTS + 1):
            required[f"artist_{i}"] = ("STRING", {"default": ""})
            required[f"weight_{i}"] = ("FLOAT", {"default": 1.0, "min": 0.0,
                                                 "max": 3.0, "step": 0.05})
        # Appended last on purpose: ComfyUI restores saved widget values
        # positionally, so a new input in the middle would shift every
        # value after it in workflows saved with older versions.
        required["deviation_gain"] = ("FLOAT", {"default": 2.0, "min": 1.0,
                                                "max": 5.0, "step": 0.25})
        required["extract_mode"] = (["contextual", "isolated"],)
        return {"required": required}

    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("positive",)
    FUNCTION = "blend"
    CATEGORY = "conditioning/anima"

    def blend(self, clip, base_prompt, blend_mode, sharpen, strength,
              deviation_gain=2.0, extract_mode="contextual", **kwargs):
        artists, raw_weights = [], []
        for i in range(1, MAX_ARTISTS + 1):
            tag = (kwargs.get(f"artist_{i}") or "").strip()
            if tag:
                artists.append(tag)
                raw_weights.append(kwargs.get(f"weight_{i}", 1.0))

        if clip is None:
            raise RuntimeError("clip input is invalid: None")

        base_prompt = base_prompt or ""

        # No artist -> behave exactly like a plain CLIP text encode.
        if not artists:
            tensor, extra = _encode(clip, base_prompt)
            return ([[tensor, extra]],)

        weights = sharpened_weights(raw_weights, sharpen)

        def full_text(artist):
            if base_prompt.strip():
                return base_prompt.rstrip() + ", " + artist
            return artist

        if blend_mode == "full_average":
            return (self._full_average(clip, artists, weights, full_text,
                                       strength),)

        if blend_mode == "per_artist_tokens":
            return (self._per_artist_tokens(clip, base_prompt, artists,
                                            weights, full_text, strength,
                                            deviation_gain, extract_mode),)

        if blend_mode == "adapter_delta":
            return (self._adapter_delta(clip, base_prompt, artists,
                                        weights, strength),)

        if blend_mode == "pooled_token":
            return (self._pooled_token(clip, base_prompt, artists, weights,
                                       full_text, strength, deviation_gain,
                                       extract_mode),)

        raise ValueError(f"unknown blend_mode: {blend_mode!r}")

    # -- shared helpers ------------------------------------------------
    @staticmethod
    def _artist_pooled(clip, base_len, artist, full_text,
                       extract_mode="contextual"):
        """Encode one artist; return (pooled artist vector, extra).

        contextual: encode base+artist, pool the trailing span.
        isolated: encode the artist tag alone, pool its whole sequence.
        """
        if extract_mode == "isolated":
            tensor, extra = _encode(clip, artist)
            print(f"[AnimaArtistBlend] '{artist}': isolated span = "
                  f"{tensor.shape[1]} tokens (whole pass)")
            return tensor.mean(dim=1, keepdim=True), extra
        tensor, extra = _encode(clip, full_text(artist))
        if tensor.shape[1] > base_len:
            span = tensor[:, base_len:, :]
        else:
            # Fallback: tokeniser merged things unexpectedly; use the
            # last token rather than failing the whole graph.
            span = tensor[:, -1:, :]
            print(f"[AnimaArtistBlend] WARNING: '{artist}' produced no "
                  f"extra tokens (len={tensor.shape[1]}, base_len="
                  f"{base_len}); using last token as its span.")
        print(f"[AnimaArtistBlend] '{artist}': span tokens = "
              f"{span.shape[1]} (total {tensor.shape[1]}, base "
              f"{base_len})")
        return span.mean(dim=1, keepdim=True), extra

    @staticmethod
    def _amplify_deviation(pooled_vecs, deviation_gain):
        if deviation_gain == 1.0 or len(pooled_vecs) <= 1:
            return pooled_vecs
        stacked = torch.stack(pooled_vecs, dim=0)
        mean_vec = stacked.mean(dim=0)
        dev_ratio = ((stacked - mean_vec).norm(dim=-1)
                     / mean_vec.norm(dim=-1).clamp(min=1e-12)).mean()
        print(f"[AnimaArtistBlend] deviation gain "
              f"{deviation_gain}: artist deviation is "
              f"{float(dev_ratio) * 100:.1f}% of the shared component")
        return [mean_vec + (v - mean_vec) * float(deviation_gain)
                for v in pooled_vecs]

    # -- mode 1: pooled virtual artist token -------------------------
    def _pooled_token(self, clip, base_prompt, artists, weights, full_text,
                      strength, deviation_gain=2.0,
                      extract_mode="contextual"):
        base_tensor, base_extra = _encode(clip, base_prompt)
        base_len = base_tensor.shape[1]

        pooled_vecs, extras = [], []
        for artist in artists:
            vec, extra = self._artist_pooled(clip, base_len, artist,
                                             full_text, extract_mode)
            pooled_vecs.append(vec)
            extras.append(extra)

        pooled_vecs = self._amplify_deviation(pooled_vecs, deviation_gain)

        blended = _blend_vectors(pooled_vecs, weights) * float(strength)
        final = torch.cat([base_tensor, blended], dim=1)

        out_extra = dict(base_extra)
        pooled = _blend_pooled(extras, weights)
        if pooled is not None:
            out_extra["pooled_output"] = pooled
        return [[final, out_extra]]

    # -- mode 3: one virtual token per artist --------------------------
    def _per_artist_tokens(self, clip, base_prompt, artists, weights,
                           full_text, strength, deviation_gain=2.0,
                           extract_mode="contextual"):
        base_tensor, base_extra = _encode(clip, base_prompt)
        base_len = base_tensor.shape[1]

        pooled_vecs, extras = [], []
        for artist in artists:
            vec, extra = self._artist_pooled(clip, base_len, artist,
                                             full_text, extract_mode)
            pooled_vecs.append(vec)
            extras.append(extra)

        pooled_vecs = self._amplify_deviation(pooled_vecs, deviation_gain)

        top = max(weights) if weights else 1.0
        top = top if top > 0 else 1.0
        tokens = [v * (float(w) / top) * float(strength)
                  for v, w in zip(pooled_vecs, weights)]
        print(f"[AnimaArtistBlend] per-artist tokens: appended "
              f"{len(tokens)} tokens after base {base_len}")
        final = torch.cat([base_tensor] + tokens, dim=1)

        out_extra = dict(base_extra)
        pooled = _blend_pooled(extras, weights)
        if pooled is not None:
            out_extra["pooled_output"] = pooled
        return [[final, out_extra]]

    # -- mode 2: full-sequence weighted average (baseline) -----------
    def _full_average(self, clip, artists, weights, full_text, strength):
        tensors, extras = [], []
        for artist in artists:
            tensor, extra = _encode(clip, full_text(artist))
            tensors.append(tensor)
            extras.append(extra)

        max_len = max(t.shape[1] for t in tensors)
        blended = None
        norm_sum = None
        for tensor, w in zip(tensors, weights):
            pad = max_len - tensor.shape[1]
            if pad > 0:
                tensor = torch.nn.functional.pad(tensor, (0, 0, 0, pad))
            term = tensor * float(w)
            blended = term if blended is None else blended + term
            n = tensor.norm(dim=-1, keepdim=True) * float(w)
            norm_sum = n if norm_sum is None else norm_sum + n
        blended = _renormalise(blended, norm_sum) * float(strength)

        out_extra = dict(extras[0])
        pooled = _blend_pooled(extras, weights)
        if pooled is not None:
            out_extra["pooled_output"] = pooled
        return [[blended, out_extra]]


    # -- adapter delta mode --------------------------------------------
    def _adapter_delta(self, clip, base_prompt, artists, weights, strength):
        base_tensor, base_extra = _encode(clip, base_prompt)
        base_len = base_tensor.shape[1]

        aligned, extras = [], []
        for artist in artists:
            # Artist FIRST: the base rows of this pass are the base as
            # read under the artist's context (causal encoder), and the
            # prefix length gives exact row alignment for free.
            tensor, extra = _encode(clip, f"{artist}, {base_prompt}")
            span_len = tensor.shape[1] - base_len
            if span_len < 1:
                raise ValueError(
                    f"AnimaArtistBlend: no prefix span detected for "
                    f"'{artist}'.")
            print(f"[AnimaArtistBlend] '{artist}': prefix span = "
                  f"{span_len} tokens (total {tensor.shape[1]}, "
                  f"base {base_len})")
            aligned.append(tensor[:, span_len:span_len + base_len, :])
            extras.append(extra)

        total_w = sum(weights)
        mean = sum(t * (w / total_w)
                   for t, w in zip(aligned, weights))
        delta = mean - base_tensor

        base_norm = base_tensor.norm(dim=-1, keepdim=True)
        unit = base_tensor / base_norm.clamp_min(1e-12)
        parallel = (delta * unit).sum(dim=-1, keepdim=True) * unit
        perp = delta - parallel
        mixed = base_tensor + strength * perp

        d = float(delta.norm(dim=-1).mean())
        b = float(base_norm.mean())
        p = float(perp.norm(dim=-1).mean())
        print(f"[AnimaArtistBlend] adapter delta: |delta| is "
              f"{100.0 * d / max(b, 1e-12):.1f}% of |base|, "
              f"perpendicular share "
              f"{100.0 * p / max(d, 1e-12):.1f}%")
        out_extra = dict(base_extra)
        pooled = _blend_pooled(extras, weights)
        if pooled is not None:
            out_extra["pooled_output"] = pooled
        return [[mixed, out_extra]]


NODE_CLASS_MAPPINGS = {
    "AnimaArtistHiddenBlend": AnimaArtistHiddenBlend,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AnimaArtistHiddenBlend": "Anima Artist Blend (Qwen hidden states)",
}
