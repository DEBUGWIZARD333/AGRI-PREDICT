import os

replacements = {
    '#43c6ac': '#16a34a',
    '#f8ffae': '#ecfccb',
    '#fda085': '#ea580c',
    '#f6d365': '#facc15',
    '#8e44ad': '#0369a1',
    '#9b59b6': '#0ea5e9',
    '#2b6f61': '#14532d',
    '#feb47b': '#facc15',
    '#ff7e5f': '#ea580c',
    '#f37335': '#0369a1',
    '#fdc830': '#0ea5e9',
    "'rgba(67,198,172": "'rgba(22,163,74",
    "'rgba(142,68,173": "'rgba(3,105,161",
    "'rgba(255,126,95": "'rgba(234,88,12",
    "'rgba(243,115,53": "'rgba(3,105,161"
}

files = ['c:/Users/Arunesh/Downloads/AGRIPREDICT-master/src/index.js', 'c:/Users/Arunesh/Downloads/AGRIPREDICT-master/src/CropProcessingPage.js']

for fp in files:
    if os.path.exists(fp):
        with open(fp, 'r', encoding='utf-8') as f:
            content = f.read()
        
        for k, v in replacements.items():
            content = content.replace(k, v)
        
        with open(fp, 'w', encoding='utf-8') as f:
            f.write(content)
print("Replaced colors successfully!")
