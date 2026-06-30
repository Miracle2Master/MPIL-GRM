import argparse
import yaml

import argparse
import yaml

class AttrDict(dict):
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--param_file", default="config/params.yml")
    parser.add_argument("--dataset", type=str, default="example")
    parser.add_argument("--net_type", type=str, default="Specific")
    parser.add_argument("--gene_num", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train_size", type=str, default="1")

    # parser.add_argument("--model_name", type=str, default="ConstrainGRN")
    args = parser.parse_args()

    # Read YAML
    with open(args.param_file, "r", encoding="utf-8") as f:
        yaml_params = yaml.safe_load(f)

    # Recursively convert nested dict to dot-accessible object
    def to_attrdict(obj):
        if isinstance(obj, dict):
            return AttrDict({k: to_attrdict(v) for k, v in obj.items()})
        elif isinstance(obj, list):
            return [to_attrdict(item) for item in obj]
        else:
            return obj

    attr_params = to_attrdict(yaml_params)
    args.__dict__.update(attr_params)

    return args


if __name__ == "__main__":
    args = parse_args()
    print(args.seed)
