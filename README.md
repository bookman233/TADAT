## Rethinking Frequency Modeling: Tail-Aware Dynamic Adversarial Training for Long-Tailed Robustness

## Dependencies
1. Install [PyTorch](https://pytorch.org/).
2. Install required python packages using the following command:
   ```bash
   pip install -r requirements.txt
   ```

## Datasets
- **Training and Evaluation data**:  
  - CIFAR10, CIFAR100, and Tiny ImageNet

## Training
Run the following command:
```bash
CUDA_VISIBLE_DEVICES=0 python TADAT.py --eta 4.0 --lamda 0.4
```

## Evaluations
Run the following command:
```bash
CUDA_VISIBLE_DEVICES=0 python eval_AA.py --arch '' --dataset '' --model_path '' --model_name '' --save_file_name ''
```

## Acknowledgements
The code refers to [BSL-AT](https://github.com/NISPLab/AT-BSL).  

We thank the authors for sharing sincerely.

## License
This project is released under the MIT License.
