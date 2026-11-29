from typing import List, Optional, Dict, Any

try:
    import torch
    from polymerge.methods.base import BaseMergeMethod
except ImportError:
    class _MockTorch:
        Tensor = object
    torch = _MockTorch()
    BaseMergeMethod = object

from polymerge.methods.validation import validated_merge

# Element count processed per chunk so that N-model stacks never allocate a
# full N x tensor buffer (embedding layers are otherwise multi-GB on GPU).
_CHUNK_ELEMS = 4 * 1024 * 1024


def _seed(parameters: Dict[str, Any]) -> int:
    return int(parameters.get("seed", 42))


def _tag(parameters: Dict[str, Any]) -> int:
    return int(parameters.get("tensor_tag", 0))


def _rand_mask(numel: int, prob: float, parameters: Dict[str, Any], source_idx: int, device) -> "torch.Tensor":
    """Deterministic chunked Bernoulli mask (bool), reproducible from `parameters["seed"]`."""
    seed = _seed(parameters)
    tag = _tag(parameters)
    mask = torch.empty(numel, dtype=torch.bool, device=device)
    for chunk_idx, start in enumerate(range(0, numel, _CHUNK_ELEMS)):
        end = min(start + _CHUNK_ELEMS, numel)
        g = torch.Generator()
        g.manual_seed((seed * 1_000_003 + tag * 1_009 + source_idx * 100_003 + chunk_idx) & 0x7FFF_FFFF)
        chunk = torch.rand(end - start, generator=g) < prob
        mask[start:end] = chunk.to(device)
    return mask


def _rand_mask_scaled(keep_prob: "torch.Tensor", parameters: Dict[str, Any], source_idx: int) -> "torch.Tensor":
    """Chunked mask where element i is kept with probability keep_prob[i]."""
    numel = keep_prob.numel()
    device = keep_prob.device
    seed = _seed(parameters)
    tag = _tag(parameters)
    mask = torch.empty(numel, dtype=torch.bool, device=device)
    for chunk_idx, start in enumerate(range(0, numel, _CHUNK_ELEMS)):
        end = min(start + _CHUNK_ELEMS, numel)
        g = torch.Generator()
        g.manual_seed((seed * 1_000_003 + tag * 1_009 + source_idx * 100_003 + chunk_idx) & 0x7FFF_FFFF)
        rand = torch.rand(end - start, generator=g).to(device)
        mask[start:end] = rand < keep_prob[start:end]
    return mask


def _masked(delta: "torch.Tensor", mask, divisor, start: int, end: int) -> "torch.Tensor":
    if mask is None:
        return delta
    div = divisor[start:end] if torch.is_tensor(divisor) else divisor
    return torch.where(mask[start:end], delta / div, torch.zeros_like(delta))


def _flats(base_f32: "torch.Tensor", source_tensors: List["torch.Tensor"]):
    return base_f32.reshape(-1), [s.reshape(-1) for s in source_tensors]


def _consensus_merge(
    base_f32: "torch.Tensor",
    source_tensors: List["torch.Tensor"],
    weights: List[float],
    masks: List[Optional["torch.Tensor"]],
    divisors: List[Any],
) -> "torch.Tensor":
    """TIES-style: weighted sum -> sign consensus -> average matching deltas."""
    numel = base_f32.numel()
    base_flat, src_flats = _flats(base_f32, source_tensors)
    acc = torch.zeros(numel, dtype=torch.float32, device=base_f32.device)

    for start in range(0, numel, _CHUNK_ELEMS):
        end = min(start + _CHUNK_ELEMS, numel)
        b = base_flat[start:end]
        for idx, (sf, w) in enumerate(zip(src_flats, weights)):
            d = sf[start:end].to(torch.float32)
            d.sub_(b)
            d = _masked(d, masks[idx], divisors[idx], start, end)
            acc[start:end].add_(d, alpha=float(w))

    consensus = torch.sign(acc)
    acc.zero_()
    counts = torch.zeros(numel, dtype=torch.int16, device=base_f32.device)

    for start in range(0, numel, _CHUNK_ELEMS):
        end = min(start + _CHUNK_ELEMS, numel)
        b = base_flat[start:end]
        sign_ref = consensus[start:end]
        for idx, (sf, w) in enumerate(zip(src_flats, weights)):
            d = sf[start:end].to(torch.float32)
            d.sub_(b)
            d = _masked(d, masks[idx], divisors[idx], start, end)
            match = torch.sign(d) == sign_ref
            acc[start:end].add_(torch.where(match, d, torch.zeros_like(d)), alpha=float(w))
            counts[start:end].add_(match.to(torch.int16))

    acc.div_(counts.clamp(min=1).to(torch.float32))
    acc.add_(base_flat)
    return acc.reshape_as(base_f32)


def _full_abs_delta(base_f32: "torch.Tensor", source_tensor: "torch.Tensor") -> "torch.Tensor":
    numel = base_f32.numel()
    base_flat = base_f32.reshape(-1)
    src_flat = source_tensor.reshape(-1)
    out = torch.empty(numel, dtype=torch.float32, device=base_f32.device)
    for start in range(0, numel, _CHUNK_ELEMS):
        end = min(start + _CHUNK_ELEMS, numel)
        d = src_flat[start:end].to(torch.float32)
        d.sub_(base_flat[start:end])
        out[start:end] = d.abs()
    return out


class LinearMerge(BaseMergeMethod):
    @validated_merge
    def merge(
        self,
        base_tensor: Optional[torch.Tensor],
        source_tensors: List[torch.Tensor],
        weights: List[float],
        densities: List[float],
        parameters: Dict[str, Any],
    ) -> torch.Tensor:
        if not source_tensors:
            raise ValueError("LinearMerge requires at least one source tensor")
        orig_dtype = source_tensors[0].dtype
        w_sum = sum(weights)
        normalize = parameters.get("normalize", True)
        if normalize and abs(w_sum) < 1e-12:
            raise ValueError(
                "LinearMerge weights sum to zero; refusing to emit an all-zero tensor. "
                "Adjust weights or set parameters.normalize=false."
            )
        norm_weights = [w / w_sum for w in weights] if normalize and w_sum != 0 else weights

        res = torch.zeros_like(source_tensors[0], dtype=torch.float32)
        for t, w in zip(source_tensors, norm_weights):
            res.add_(t.to(torch.float32), alpha=float(w))
        return res.to(orig_dtype)

class SlerpMerge(BaseMergeMethod):
    @validated_merge
    def merge(
        self,
        base_tensor: Optional[torch.Tensor],
        source_tensors: List[torch.Tensor],
        weights: List[float],
        densities: List[float],
        parameters: Dict[str, Any],
    ) -> torch.Tensor:
        if len(source_tensors) > 2:
            raise ValueError(
                f"slerp supports exactly 2 models, got {len(source_tensors)}. "
                "Use nuslerp/karcher for multi-model blending."
            )
        if not source_tensors:
            raise ValueError("SlerpMerge requires at least one source tensor")
        orig_dtype = source_tensors[0].dtype
        t0 = source_tensors[0].to(torch.float32)
        t1 = source_tensors[1].to(torch.float32) if len(source_tensors) > 1 else t0
        if len(weights) > 1:
            w_sum = float(weights[0] + weights[1])
            t = float(weights[1]) / w_sum if abs(w_sum) > 1e-12 else 0.5
        else:
            t = 0.5
        t = min(1.0, max(0.0, t))

        t0_norm = t0 / torch.norm(t0).clamp(min=1e-8)
        t1_norm = t1 / torch.norm(t1).clamp(min=1e-8)
        dot = (t0_norm * t1_norm).sum().clamp(-1.0 + 1e-7, 1.0 - 1e-7)

        omega = torch.acos(dot)
        sin_omega = torch.sin(omega)
        if sin_omega.abs() < 1e-6:
            res = (1.0 - t) * t0 + t * t1
        else:
            scale0 = torch.sin((1.0 - t) * omega) / sin_omega
            scale1 = torch.sin(t * omega) / sin_omega
            res = scale0 * t0 + scale1 * t1
        return res.to(orig_dtype)

class TaskArithmeticMerge(BaseMergeMethod):
    @validated_merge
    def merge(
        self,
        base_tensor: Optional[torch.Tensor],
        source_tensors: List[torch.Tensor],
        weights: List[float],
        densities: List[float],
        parameters: Dict[str, Any],
    ) -> torch.Tensor:
        if base_tensor is None:
            raise ValueError("Task Arithmetic requires a base_model")
        orig_dtype = base_tensor.dtype
        base_f32 = base_tensor.to(torch.float32)
        merged_delta = torch.zeros_like(base_f32)

        for s, w in zip(source_tensors, weights):
            delta = s.to(torch.float32) - base_f32
            merged_delta.add_(delta, alpha=float(w))

        scale = float(parameters.get("scaling_factor", 1.0))
        res = base_f32 + merged_delta * scale
        return res.to(orig_dtype)

class DareTiesMerge(BaseMergeMethod):
    @validated_merge
    def merge(
        self,
        base_tensor: Optional[torch.Tensor],
        source_tensors: List[torch.Tensor],
        weights: List[float],
        densities: List[float],
        parameters: Dict[str, Any],
    ) -> torch.Tensor:
        if base_tensor is None:
            raise ValueError("DARE-TIES requires a base_model")
        orig_dtype = base_tensor.dtype
        base_f32 = base_tensor.to(torch.float32)
        numel = base_f32.numel()
        masks: List[Optional[torch.Tensor]] = []
        divisors: List[float] = []

        for idx, d in enumerate(densities):
            if d < 1.0:
                masks.append(_rand_mask(numel, float(d), parameters, idx, base_f32.device))
                divisors.append(float(d))
            else:
                masks.append(None)
                divisors.append(1.0)

        res = _consensus_merge(base_f32, source_tensors, weights, masks, divisors)
        return res.to(orig_dtype)

class DellaMerge(BaseMergeMethod):
    @validated_merge
    def merge(
        self,
        base_tensor: Optional[torch.Tensor],
        source_tensors: List[torch.Tensor],
        weights: List[float],
        densities: List[float],
        parameters: Dict[str, Any],
    ) -> torch.Tensor:
        if base_tensor is None:
            raise ValueError("DELLA requires a base_model")
        orig_dtype = base_tensor.dtype
        base_f32 = base_tensor.to(torch.float32)
        epsilon = float(parameters.get("epsilon", 0.15))
        if not (0.0 <= epsilon <= 1.0):
            raise ValueError(f"DELLA epsilon must be in [0, 1], got {epsilon}")
        numel = base_f32.numel()
        masks: List[Optional[torch.Tensor]] = []
        divisors: List[float] = []

        for idx, (s, d) in enumerate(zip(source_tensors, densities)):
            if d >= 1.0:
                masks.append(None)
                divisors.append(1.0)
                continue
            abs_d = _full_abs_delta(base_f32, s)
            k = max(1, int(d * numel))
            top_vals, _ = torch.topk(abs_d, k, largest=True)
            threshold = top_vals[-1].clamp(min=1e-8)
            prob = torch.clamp((abs_d / threshold) * d, max=1.0)
            del abs_d, top_vals
            # Rescale by the actual keep probability, so d -> 0 cannot blow up.
            # FP16 halves the retained per-source buffer: 5 x 2.15 GB -> 5.4 GB.
            keep_prob = (prob * (1.0 - epsilon) + epsilon).clamp(min=epsilon).to(torch.float16)
            del prob
            masks.append(_rand_mask_scaled(keep_prob, parameters, idx))
            # element-wise divisor used where the mask kept the delta
            divisors.append(keep_prob)

        res = _consensus_merge(base_f32, source_tensors, weights, masks, divisors)
        return res.to(orig_dtype)

class OmnimergeV2Merge(BaseMergeMethod):
    @validated_merge
    def merge(
        self,
        base_tensor: Optional[torch.Tensor],
        source_tensors: List[torch.Tensor],
        weights: List[float],
        densities: List[float],
        parameters: Dict[str, Any],
    ) -> torch.Tensor:
        if base_tensor is None:
            raise ValueError("Omnimerge v2 requires a base_model")
        orig_dtype = base_tensor.dtype
        base_f32 = base_tensor.to(torch.float32)
        numel = base_f32.numel()
        darex_q = float(parameters.get("darex_q", 0.75))
        if not (0.0 < darex_q <= 1.0):
            raise ValueError(f"darex_q must be in (0, 1], got {darex_q}")
        features = parameters.get("features", ["obim", "darex", "emr"])
        masks: List[Optional[torch.Tensor]] = []
        divisors: List[float] = []

        for idx, (s, d) in enumerate(zip(source_tensors, densities)):
            if d >= 1.0:
                masks.append(None)
                divisors.append(1.0)
                continue
            if "obim" in features:
                abs_d = _full_abs_delta(base_f32, s)
                k = max(1, int(d * numel))
                _, top_idx = torch.topk(abs_d.reshape(-1), k, largest=True, sorted=False)
                mask = torch.zeros(numel, dtype=torch.bool, device=base_f32.device)
                mask[top_idx] = True
                del abs_d, top_idx
            else:
                mask = _rand_mask(numel, float(d), parameters, idx, base_f32.device)
            masks.append(mask)
            divisors.append(darex_q if "darex" in features else float(d))

        if "emr" in features:
            res = self._emr_merge(base_f32, source_tensors, weights, masks, divisors)
        else:
            res = _consensus_merge(base_f32, source_tensors, weights, masks, divisors)
        return res.to(orig_dtype)

    @staticmethod
    def _emr_merge(base_f32, source_tensors, weights, masks, divisors) -> torch.Tensor:
        numel = base_f32.numel()
        base_flat, src_flats = _flats(base_f32, source_tensors)

        weighted_sum = torch.zeros(numel, dtype=torch.float32, device=base_f32.device)
        for start in range(0, numel, _CHUNK_ELEMS):
            end = min(start + _CHUNK_ELEMS, numel)
            b = base_flat[start:end]
            for idx, (sf, w) in enumerate(zip(src_flats, weights)):
                d = sf[start:end].to(torch.float32)
                d.sub_(b)
                d = _masked(d, masks[idx], divisors[idx], start, end)
                weighted_sum[start:end].add_(d, alpha=float(w))
        consensus = torch.sign(weighted_sum)
        del weighted_sum

        res = torch.empty(numel, dtype=torch.float32, device=base_f32.device)
        for start in range(0, numel, _CHUNK_ELEMS):
            end = min(start + _CHUNK_ELEMS, numel)
            b = base_flat[start:end]
            max_abs = torch.zeros(end - start, dtype=torch.float32, device=base_f32.device)
            agree = torch.zeros(end - start, dtype=torch.bool, device=base_f32.device)
            sign_ref = consensus[start:end]
            for idx, sf in enumerate(src_flats):
                d = sf[start:end].to(torch.float32)
                d.sub_(b)
                d = _masked(d, masks[idx], divisors[idx], start, end)
                max_abs = torch.maximum(max_abs, d.abs())
                agree |= torch.sign(d) == sign_ref
            chunk = torch.where(agree, sign_ref * max_abs, torch.zeros_like(max_abs))
            res[start:end] = b + chunk
        return res.reshape_as(base_f32)

class ModelStockMerge(BaseMergeMethod):
    @validated_merge
    def merge(
        self,
        base_tensor: Optional[torch.Tensor],
        source_tensors: List[torch.Tensor],
        weights: List[float],
        densities: List[float],
        parameters: Dict[str, Any],
    ) -> torch.Tensor:
        if base_tensor is None or len(source_tensors) < 2:
            return LinearMerge().merge(base_tensor, source_tensors, weights, densities, parameters)
        orig_dtype = base_tensor.dtype
        base_f32 = base_tensor.to(torch.float32)
        numel = base_f32.numel()
        base_flat, src_flats = _flats(base_f32, source_tensors)

        K = len(source_tensors)
        dots = [[0.0] * K for _ in range(K)]
        norms = [0.0] * K
        # chunked deltas: cos similarity only needs scalars, never full deltas
        for start in range(0, numel, _CHUNK_ELEMS):
            end = min(start + _CHUNK_ELEMS, numel)
            b = base_flat[start:end]
            deltas = []
            for sf in src_flats:
                d = sf[start:end].to(torch.float32)
                d.sub_(b)
                deltas.append(d)
            for i in range(K):
                norms[i] += float(torch.dot(deltas[i], deltas[i]))
                for j in range(i + 1, K):
                    dots[i][j] += float(torch.dot(deltas[i], deltas[j]))

        norm_vals = [max(v, 1e-12) ** 0.5 for v in norms]
        cos_sims = []
        for i in range(K):
            for j in range(i + 1, K):
                cos_sims.append(dots[i][j] / (norm_vals[i] * norm_vals[j]))
        avg_cos = min(max(sum(cos_sims) / len(cos_sims), -1.0 + 1e-7), 1.0 - 1e-7)

        gamma = (K * avg_cos) / (1.0 + (K - 1) * avg_cos)
        if abs(1.0 + (K - 1) * avg_cos) < 1e-6:
            gamma = 1.0

        res = base_f32.clone()
        mean_delta = torch.zeros(numel, dtype=torch.float32, device=base_f32.device)
        for start in range(0, numel, _CHUNK_ELEMS):
            end = min(start + _CHUNK_ELEMS, numel)
            b = base_flat[start:end]
            mean_delta[start:end] = 0.0
            for sf in src_flats:
                mean_delta[start:end].add_(sf[start:end].to(torch.float32) - b)
            mean_delta[start:end].div_(K)
        res.add_(mean_delta, alpha=float(gamma))
        return res.to(orig_dtype)

class SCEMerge(BaseMergeMethod):
    @validated_merge
    def merge(
        self,
        base_tensor: Optional[torch.Tensor],
        source_tensors: List[torch.Tensor],
        weights: List[float],
        densities: List[float],
        parameters: Dict[str, Any],
    ) -> torch.Tensor:
        if base_tensor is None:
            return LinearMerge().merge(base_tensor, source_tensors, weights, densities, parameters)
        orig_dtype = base_tensor.dtype
        base_f32 = base_tensor.to(torch.float32)
        numel = base_f32.numel()
        base_flat, src_flats = _flats(base_f32, source_tensors)
        res = base_f32.clone()
        res_flat = res.reshape(-1)

        for start in range(0, numel, _CHUNK_ELEMS):
            end = min(start + _CHUNK_ELEMS, numel)
            b = base_flat[start:end]
            deltas = []
            for sf in src_flats:
                d = sf[start:end].to(torch.float32)
                d.sub_(b)
                deltas.append(d)
            stack = torch.stack(deltas, dim=0)
            del deltas
            weights_sce = torch.softmax(stack.abs(), dim=0)
            merged_delta = (stack * weights_sce).sum(dim=0)
            res_flat[start:end].add_(merged_delta)
            del stack, weights_sce, merged_delta
        return res.to(orig_dtype)

class PassthroughMerge(BaseMergeMethod):
    @validated_merge
    def merge(
        self,
        base_tensor: Optional[torch.Tensor],
        source_tensors: List[torch.Tensor],
        weights: List[float],
        densities: List[float],
        parameters: Dict[str, Any],
    ) -> torch.Tensor:
        target = source_tensors[0] if source_tensors else base_tensor
        if target is None:
            raise ValueError("PassthroughMerge requires a base or source tensor")
        return target.clone()

try:
    from polymerge.methods.advanced import KarcherMerge, NuSlerpMerge, NearSwapMerge
except ImportError:
    KarcherMerge = object
    NuSlerpMerge = object
    NearSwapMerge = object

METHODS_REGISTRY: Dict[str, BaseMergeMethod] = {
    "linear": LinearMerge(),
    "slerp": SlerpMerge(),
    "nuslerp": NuSlerpMerge(),
    "karcher": KarcherMerge(),
    "nearswap": NearSwapMerge(),
    "task_arithmetic": TaskArithmeticMerge(),
    "dare_ties": DareTiesMerge(),
    "ties": DareTiesMerge(),
    "della": DellaMerge(),
    "omnimerge_v2": OmnimergeV2Merge(),
    "model_stock": ModelStockMerge(),
    "sce": SCEMerge(),
    "passthrough": PassthroughMerge(),
}

def get_merge_method(name: str) -> BaseMergeMethod:
    method = METHODS_REGISTRY.get(name.lower())
    if not method:
        raise ValueError(f"Unknown merge method: {name}. Available: {list(METHODS_REGISTRY.keys())}")
    return method
