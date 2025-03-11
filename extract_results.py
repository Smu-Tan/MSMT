import argparse
import os
import pandas as pd
import json

def load_score(file_path, metric):
    """ Utility function to read a score from a file """
    try:
        with open(file_path, 'r') as file:
            if metric in ['bleu', 'chrf']:
                # Read JSON formatted score
                data = json.load(file)
                score = data.get('score')
            elif metric == 'wmt22_comet_da':
                # Read plain text score
                first_line = file.readline().strip()
                score = float(first_line.split(': ')[1])*100
            else:
                raise ValueError(f"Unknown metric format for {metric}")
        return float(score)
    except Exception as e:
        print(f"Error reading {file_path}: {str(e)}")
        return None

def discover_language_pairs(result_folder):
    """ Discover language pairs in the result folder """
    return [name for name in os.listdir(result_folder) if os.path.isdir(os.path.join(result_folder, name))]

def fetch_scores(result_folder, language_pairs, metrics):
    """ Fetch scores for all metrics and language pairs """
    scores = {}
    for pair in language_pairs:
        pair_scores = {}
        for metric in metrics:
            score_file = os.path.join(result_folder, pair, pair + '_' + metric + '.txt')
            score = load_score(score_file, metric)
            pair_scores[metric] = score
        scores[pair] = pair_scores
    return scores

def sort_language_pairs(language_pairs):
    """ Sort language pairs with en-xx first, then xx-en """
    en_first = sorted([pair for pair in language_pairs if pair.startswith('en-')])
    xx_first = sorted([pair for pair in language_pairs if not pair.startswith('en-')])
    return en_first + xx_first

def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Generate translation metric scores table.')
    parser.add_argument('--result_folder', type=str, required=True, help='Folder containing result files')
    args = parser.parse_args()

    # Discover language pairs
    language_pairs = discover_language_pairs(args.result_folder)
    metrics = ['bleu', 'chrf', 'wmt22_comet_da']

    # Sort language pairs
    sorted_language_pairs = sort_language_pairs(language_pairs)

    # Fetch scores
    scores = fetch_scores(args.result_folder, sorted_language_pairs, metrics)

    # Create DataFrame from the nested dictionary
    df = pd.DataFrame(scores)

    # Sort columns based on the sorted language pairs
    df = df[sorted_language_pairs]
    
    # Calculate the average across all language pairs for each metric
    df['avg'] = df.mean(axis=1)
    
    # Reorder columns to put 'avg' as the first column
    cols = ['avg'] + sorted_language_pairs
    df = df[cols]

    # Format the output (4 decimal places)
    pd.set_option('display.float_format', '{:.2f}'.format)
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', None)

    # Print DataFrame in a pretty format
    print(df)

if __name__ == '__main__':
    main()