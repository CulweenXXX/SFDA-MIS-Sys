#!/usr/bin/env bash

export PYTHONPATH=.

python method/abdomen/supervised_check.py --source ct --gpu 0 &
python method/abdomen/supervised_check.py --source mr --gpu 1 &


python method/mmwhs/supervised_check.py --source ct --gpu 2 &
python method/mmwhs/supervised_check.py --source mr --gpu 3 &