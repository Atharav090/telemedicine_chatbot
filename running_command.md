pip install -r requirements.txt

python backend.py

python precompute_artifacts.py --data_dir Dataset --artifacts_dir artifacts

python diagnostic_model.py

python rl_agent.py

python text_gan.py

python eval_distilbert.py

python eval_mlp.py

python eval_framework.py

python [plot_comparison.py](http://_vscodecontentref_/22)

python [test_retrieve.py](http://_vscodecontentref_/24)
