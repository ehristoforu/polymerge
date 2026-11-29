import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Any
import numpy as np

class GGUFReaderWrapper:
    def __init__(self, gguf_path: Path):
        self.gguf_path = gguf_path
        from gguf import GGUFReader
        self.reader = GGUFReader(str(gguf_path))
        self.tensor_info: Dict[str, Any] = {t.name: t for t in self.reader.tensors}

    @property
    def tensor_names(self) -> List[str]:
        return list(self.tensor_info.keys())

    def get_tensor_f32(self, name: str) -> Optional[np.ndarray]:
        t_info = self.tensor_info.get(name)
        if t_info is None:
            return None
        from gguf.quants import dequantize
        arr = dequantize(t_info.data, t_info.tensor_type)
        return arr.reshape(t_info.shape)

    def get_tensor_type(self, name: str):
        t_info = self.tensor_info.get(name)
        return t_info.tensor_type if t_info else None

    @property
    def architecture(self) -> Optional[str]:
        value = self.get_field_value("general.architecture")
        return str(value) if value is not None else None

    def get_field_value(self, key: str):
        fields = getattr(self.reader, "fields", None) or {}
        field = fields.get(key)
        if field is None:
            return None
        try:
            value = field.contents()
        except Exception:
            return None
        if isinstance(value, np.ndarray):
            value = value.tolist()
        return value

    def iter_metadata(self):
        """Yield (key, value, value_type, sub_type) for every KV pair."""
        from gguf import GGUFValueType
        fields = getattr(self.reader, "fields", None) or {}
        for key, field in fields.items():
            try:
                value = field.contents()
            except Exception:
                continue
            if value is None:
                continue
            if isinstance(value, np.ndarray):
                value = value.tolist()
            # contents() already returns a list for arrays and a scalar otherwise.
            types = getattr(field, "types", []) or []
            if not types:
                continue
            value_type = types[0]
            sub_type = types[-1] if value_type == GGUFValueType.ARRAY else None
            yield key, value, value_type, sub_type

class GGUFWriterWrapper:
    def __init__(self, output_path: Path, arch_name: str = "llama"):
        self.output_path = output_path
        from gguf import GGUFWriter
        # Without use_temp_file every output tensor stays in RAM until write():
        # a 35B F16 model would hold ~72 GB in memory.
        self.writer = GGUFWriter(str(output_path), arch_name, use_temp_file=True)
        # Spool on the destination filesystem instead of a possibly tmpfs /tmp.
        self._old_tempdir = tempfile.tempdir
        tempfile.tempdir = str(Path(output_path).resolve().parent)

    def add_tensor(self, name: str, data: np.ndarray, raw_dtype=None):
        if raw_dtype is not None:
            self.writer.add_tensor(name, data, raw_dtype=raw_dtype)
        else:
            self.writer.add_tensor(name, data)

    def copy_metadata_from(self, source_reader: "GGUFReaderWrapper") -> int:
        """Best-effort copy of tokenizer / hyperparameter KV pairs from a base GGUF."""
        copied = 0
        for key, value, value_type, sub_type in source_reader.iter_metadata():
            # The writer emits these header fields itself.
            if key == "general.architecture" or key.startswith("GGUF."):
                continue
            try:
                self.writer.add_key_value(key, value, value_type, sub_type)
                copied += 1
            except Exception:
                continue
        return copied

    def write(self):
        try:
            self.writer.write_header_to_file()
            self.writer.write_kv_data_to_file()
            self.writer.write_tensors_to_file()
            self.writer.close()
        finally:
            tempfile.tempdir = self._old_tempdir
