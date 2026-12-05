import json 
import onnxruntime_genai as og



model=og.Model('src/phi35-onnx/cpu_and_mobile/cpu-int4-awq-block-128-acc-level-4')

tokenizer=og.Tokenizer(model) #TOKEN 


message=[{'role':'user','content':'What is 2+2? Answer only with the number!'}] 
prompt=tokenizer.apply_chat_template(json.dumps(message),add_generation_prompt=True) #chuyen message sang JSON va them prompt cho model hieu



input_token=tokenizer.encode(prompt) #ma hoa thanh van ban
param=og.GeneratorParams(model) # khởi tạo tham số sinh văn bản ví dụ
param.set_search_options(max_length=len(input_token)+5,temperature=0.1) #cài đặt tham số sinh văn bản)

generator=og.Generator(model,param)
# khởi tạo generator với model và tham số sinh văn bản
generator.append_tokens(input_token) # thêm token vào generator


output_token=[]

while not generator.is_done():
    generator.generate_next_token()
    output_token.extend(generator.get_next_tokens())
'''
• output_token = []: Tạo một danh sách rỗng để hứng các token mới do AI sinh ra.
• while not generator.is_done():: Vòng lặp chạy liên tục cho đến khi gặp 1 trong 2 điều kiện dừng:
	1. Mô hình tự sinh ra token kết thúc câu (ví dụ: <|end|> hoặc <|endoftext|>).
	2. Tổng số token chạm ngưỡng max_length bạn đã cài đặt trong param.
• generator.generate_next_token(): Yêu cầu mô hình tính toán và dự đoán 1 token tiếp theo hợp lý nhất.
• generator.get_newly_generated_tokens(): Lấy ra token vừa mới được sinh ra ở bước trên (trả về dạng mảng 1 phần tử).
• output_token.extend(...): Nối token mới đó vào danh sách kết quả output_token.
'''
print(tokenizer.decode(output_token).strip()) # giải mã token thành văn bản và in ra kết quả