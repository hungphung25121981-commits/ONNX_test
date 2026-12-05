import onnxruntime as ort 
import numpy as np




session=ort.InferenceSession("add_one.onnx")



input_name=session.get_inputs()[0].name
ten=session.get_outputs()[0].name

print(f"Input name: {input_name}")
print(f"Output name: {ten}")



x=np.array([[10.0,11.0,12.0]],dtype=np.float32)
output=session.run(
    output_names=[ten],
    input_feed={
    f"{input_name}": x})


print("output:",output[0])# output: [[11. 12. 13.]],dtype=float32 neen lay [0]