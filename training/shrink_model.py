"""Halve the exported network's file: store the weights as 16-bit floats, which are 32-bit again once loaded.

    python shrink_model.py ../data/run_gpu/model.onnx ../app/model.onnx
"""
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper

source, target = sys.argv[1:]
model = onnx.load(source)
graph, casts = model.graph, []
for w in graph.initializer:
    values = numpy_helper.to_array(w)
    if values.dtype == np.float32 and values.size > 256 and np.abs(values).max() < 65000:
        name = w.name
        w.CopyFrom(numpy_helper.from_array(values.astype(np.float16), name + "_16"))
        casts.append(helper.make_node("Cast", [name + "_16"], [name], to=onnx.TensorProto.FLOAT))
nodes = [*casts, *graph.node]
del graph.node[:]
graph.node.extend(nodes)
onnx.checker.check_model(model)
onnx.save(model, target)
print(f"{len(casts)} tensors stored in 16 bits")
