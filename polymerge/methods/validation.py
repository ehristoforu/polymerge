from functools import wraps


def validated_merge(fn):
    """Reject mismatched tensor/weight/density lists instead of silently zipping."""

    @wraps(fn)
    def wrapper(self, base_tensor, source_tensors, weights, densities, parameters):
        if not source_tensors:
            raise ValueError("Merge requires at least one source tensor")
        if len(weights) != len(source_tensors):
            raise ValueError(
                f"Got {len(source_tensors)} source tensors but {len(weights)} weights; "
                "one weight per source is required."
            )
        if len(densities) != len(source_tensors):
            raise ValueError(
                f"Got {len(source_tensors)} source tensors but {len(densities)} densities; "
                "one density per source is required."
            )
        return fn(self, base_tensor, source_tensors, weights, densities, parameters)

    return wrapper
