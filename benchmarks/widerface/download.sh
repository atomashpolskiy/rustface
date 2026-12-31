#!/bin/sh
# Downloads the WIDER FACE validation set, the official evaluation tools and the weights of other detectors to `data`.
# This takes about 1.1 GB. See README.md for the licenses.
set -eu
cd "$(dirname "$0")"
mkdir -p data/dl data/weights
cd data

fetch() { # <sha256> <file> <url>
    [ -f "$2" ] || { echo "$2"; curl -sSfL -o "$2.part" "$3"; mv "$2.part" "$2"; }
    echo "$1  $2" | shasum -a 256 -c - >/dev/null || { echo "$2 is not the expected file" >&2; exit 1; }
}

hf=https://huggingface.co
wider=$hf/datasets/CUHK-CSE/wider_face/resolve/db171f1b7fedf4d3453e81297ff02f9915356d19/data
fetch f9efbd09f28c5d2d884be8c0eaef3967158c866a593fc36ab0413e4b2a58a17a dl/WIDER_val.zip $wider/WIDER_val.zip
fetch 1cf49c8243fa8a1632efe7f6aa09fd7a3994ac838c9008bdbc9dd1d547bb234a dl/eval_tools.zip http://shuoyang1213.me/WIDERFACE/support/eval_script/eval_tools.zip
[ -d val ] || { unzip -q dl/WIDER_val.zip -d val.part; mv val.part val; }
[ -d eval_tools ] || { unzip -q dl/eval_tools.zip -d eval_tools.part; mv eval_tools.part eval_tools; }

scrfd=$hf/RuteNL/SCRFD-face-detection-ONNX/resolve/main
fetch 72ce8732254ed6678d78e8a8c4b8bf2d4258128afe714edec877eaa90f7b7958 weights/scrfd_500m.onnx $scrfd/500m.onnx
fetch 17c53cd387483b5b14f342568b1f23d9f15ee89b460e432c96dc1f273dc0ec92 weights/scrfd_1g.onnx $scrfd/1g.onnx
fetch 3f1ac54e769cb5fd76eda11ac3c088eed78d1f51a935a839d04d49b0e770219e weights/scrfd_2.5g_bnkps.onnx $scrfd/2.5g_bnkps.onnx
fetch 5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91 weights/scrfd_10g_bnkps.onnx $scrfd/10g_bnkps.onnx
fetch 5fb6dce6dbdb3a2866ec401297fca008fbd48ea768ed2edb33546a8d7c3ae39d weights/scrfd_34g.onnx $scrfd/34g.onnx
yunet=https://raw.githubusercontent.com/ShiqiYu/YuNet.train/3e238d4f3653cfcc0e17ec8f744146a845967a00/onnx
fetch 25a606a145a5b6d7271ae138fbd00eba91dad8b83222ae3f2c7ecd0f4a7b0e31 weights/yunet_n.onnx $yunet/yunet_n_640_640.onnx
fetch 8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4 weights/yunet_s.onnx $yunet/yunet_s_640_640.onnx
fetch b7a7acab55e104dce6f32cdfff929bd83946da5cd869b9e2e9bdffafd1b7e4a5 weights/retinaface_mnet025.onnx $hf/tysirai/RetinaFace-MobileNet0.25-ONNX/resolve/main/retinaface_mv1_0.25.onnx
fetch ea3f7d12894980d52d3fd7f3f5cab463d48e9cfbcc06f40616bdeeab3e3f31d1 weights/retinaface_r50.onnx $hf/nakamura196/retinaface-r50-onnx/resolve/main/retinaface_r50.onnx
fetch 5eb313487027cc00ef89b671916cd72d9c876f5a3981afd74f4e7e7a422ea296 weights/yolov11x_adamcodd.onnx $hf/AdamCodd/YOLOv11x-face-detection/resolve/main/model.onnx
fetch 61d8cf127ff377939cf009565457aaddf216f4d9fdd9ac24f5aab3cb10ee67b5 weights/yolov11n-face.onnx https://github.com/akanametov/yolo-face/releases/download/1.0.0/yolov11n-face.onnx
echo "Everything is present"
