import subprocess

categories = [
    "bottle", "cable", "capsule", "grid", 
    "leather", "metal_nut", "pill", "screw", 
    "tile", "toothbrush", "wood", "zipper"
]

results_path = "C:/projetos/masters-project/results/"
checkpoints_path = "C:/projetos/masters-project/checkpoints/"

for category in categories:
    print(f"Processando categoria: {category}")
    
    command = [
        "python", 
        "main.py", 
        "run",
        f"--category={category}", 
        f"--data_root=C:/projetos/masters-project/data/mvtec_anomaly_detection", 
        f"--save_dir={checkpoints_path}{category}", 
        f"--results_csv={results_path}{category}_results.csv"
    ]
    
    result = subprocess.run(command, capture_output=True, text=True)
    
    if result.returncode == 0:
        print(f"Execução da categoria {category} concluída com sucesso.")
    else:
        print(f"Erro ao executar a categoria {category}:")
        print(result.stderr)

print("Todos os scripts foram processados.")