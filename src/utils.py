import re
import math
import hashlib
import difflib
import pandas
import numpy
try:
    import nltk
except ImportError:
    nltk = None

from scipy.stats import wilcoxon, binomtest
try:
    from statsmodels.stats.contingency_tables import mcnemar
except ImportError:
    mcnemar = None
from sklearn.metrics import accuracy_score


def word_tokenize(text):
    """
    Function that tokenizes texts into a list of words.
    """
    if nltk is not None:
        return nltk.RegexpTokenizer(r'[ ,;;.!?:-]+', gaps = True).tokenize(text)
    return [w for w in re.split(r'[ ,;;.!?:-]+', text) if w]


def measure_token_lengths(df, label):
    """
    Function that measures token lengths for a dataframe.
    """
    return [len(word_tokenize(text)) for text in df[label]]


def generate_hash(text: str) -> str:
    """
    This function encodes a text using SHA-3 512 bits (64 bytes).
    The encoded sequence is a string of 128 hexadecimal characters.
    
    Arguments
    ---------
    text: The text to be encoded (str).

    Returns
    -------
    <object>: the encoded sequence (str).
    """
    return hashlib.sha3_512(text.encode('utf-8')).hexdigest()


def preprocess_hf_dataset_to_messages(row):
    """
    This function formats a HF dataset to a messages conversational template.

    Arguments
    ---------
    row: the huggingface dataset row containing the id, question, answer and category.

    Returns
    -------
    <object>: the formatted messages object.
    """
    return {
        'messages': [
            {
                'role': 'user',
                'content': row['question']
            },
            {
                'role': 'assistant',
                'content': row['answer']
            }
        ]
    }


def extract_letter(answer: str) -> str:
    """
    Extracts the answer letter (Α-Ω) from the provided string.

    Parameters
    -----------
    answer (str): The answer text from which the letter should be extracted.

    Returns:
    -----------
    str: The extracted letter (Α-Ω) if found, otherwise 'No match'.
    """

    # Define a regex pattern to match the letter in the expected formats.
    # Search for single letters in range Α-Ω excluding the greek articles 'Ο' and 'Η'. 
    if (match := re.search(r'\b[Α-ΖΘ-ΞΠ-Ω]\b', answer)):
        return match.group(0)

    return 'No match'


def extract_letter_from_generated_answer(answer: str, possible_answers: str) -> str:
    """
    Extracts the answer letter (Α-Ω) from the generated answer using Regex and Fuzzy Matching.
    Combines layout/article-guarded regexes, Greek keyword matching, valid-option-letter
    validation, and sentence-level fuzzy text matching.

    Parameters
    -----------
    answer (str): The answer text from which the letter should be extracted.
    possible_answers (str): A string containing all possible answers separated by double newlines.

    Returns
    --------
    str: The extracted letter (Α-Ω) if found, otherwise 'No match'.
    """
    # Guard against NaN, None, non-string, or blank values.
    if answer is None or (isinstance(answer, float) and math.isnan(answer)):
        return 'No match'
    if not isinstance(answer, str) or not answer.strip():
        return 'No match'

    raw = answer.replace('\r\n', '\n').strip()

    # Safely extract and format options (handles str, list, or None; CRLF-safe).
    if isinstance(possible_answers, str):
        raw_options = possible_answers.replace('\r\n', '\n').strip().split('\n\n')
    elif isinstance(possible_answers, list):
        raw_options = possible_answers
    else:
        raw_options = []

    options = [opt.strip() for opt in raw_options if isinstance(opt, str) and opt.strip()]
    valid_letters = {opt[0] for opt in options if opt}
    options_without_letter = [
        re.sub(r'^[Α-Ω][.:)]\s*[\'"]?', '', opt).strip(' "\'')
        for opt in options
    ]

    def is_valid(letter: str) -> bool:
        return bool(letter) and (not valid_letters or letter in valid_letters)

    # Case 1: Very short answer length (e.g., "Α", "Β.", "(Γ)", "**Δ").
    if len(raw) < 4:
        if (match := re.search(r'\b([Α-Ω])\b', raw)) and is_valid(match.group(1)):
            return match.group(1)

    # Case 2: Exact option match (raw or whitespace-normalized).
    if raw in options:
        return raw[0]
    norm_raw = ' '.join(raw.split())
    norm_options = [' '.join(opt.split()) for opt in options]
    if norm_raw in norm_options:
        return options[norm_options.index(norm_raw)][0]

    # Case 3: Bold letter detection (e.g., **Α**, **Β.**, **Γ)**).
    if (match := re.search(r'\*\*([Α-Ω])[.:)]*\*\*', raw)) and is_valid(match.group(1)):
        return match.group(1)

    # Case 4: Letter isolated on its own line.
    if (match := re.search(r'\n([Α-Ω])\n', raw)) and is_valid(match.group(1).strip()):
        return match.group(1).strip()

    # Case 5: Response begins with letter followed by newline.
    if (match := re.search(r'^([Α-Ω])\n', raw)) and is_valid(match.group(1).strip()):
        return match.group(1).strip()

    # Case 6: Letter at start of response (excluding Greek articles Η, Ο).
    if (match := re.match(r'^([Α-ΖΘ-ΞΠ-Ω])(?:[.)\s]|$)', raw)) and is_valid(match.group(1)):
        return match.group(1)

    # Case 7: Greek article letters Η/Ο at start of response only if punctuated or standalone.
    if (match := re.match(r'^([ΗΟ])(?:[.)]|$)', raw)) and is_valid(match.group(1)):
        return match.group(1)

    # Case 8: Keyword phrase extraction (Greek answer/choice phrases).
    keyword_pattern = (
        r'(?:[αΑ]πάντηση|[εΕ]πιλογή)'
        r'(?:\s+από\s+τις\s+διαθέσιμες)?'
        r'(?:\s*είναι(?:\s+(?:ο|η|το|οι|τα))?)?'
        r'(?:\s+το\s+γράμμα)?'
        r'(?:\s+η\s+επιλογή)?'
        r'\s*[:.]?\s*(?:\*+)?[\'\"]?[\(]?\s*(?P<letter>[Α-Ω])\b'
    )
    if (match := re.search(keyword_pattern, raw)) and is_valid(match.group('letter')):
        return match.group('letter')

    # Case 9: Fallback single non-article letter at start of response.
    if (match := re.match(r'^([Α-ΖΘ-ΞΠ-Ω])\b', raw)) and is_valid(match.group(1)):
        return match.group(1)

    # Case 10: Option text matching (exact substring + sentence-level fuzzy matching).
    clean_answer = ' '.join(raw.lower().split())
    answer_sentences = re.split(r'[.!?]\s+', clean_answer)

    best_ratio = 0.0
    best_match_index = -1

    for i, option_text in enumerate(options_without_letter):
        opt_lower = ' '.join(option_text.strip('"\' .').lower().split())
        if not opt_lower:
            continue

        # Case 10a: Substring match.
        if opt_lower in clean_answer:
            return options[i][0]

        # Case 10b: Sentence-level fuzzy matching.
        for sentence in answer_sentences:
            ratio = difflib.SequenceMatcher(None, opt_lower, sentence).ratio()
            if ratio > best_ratio:
                best_ratio = ratio
                best_match_index = i

    # Threshold for acceptable fuzzy match.
    if best_ratio > 0.75 and best_match_index != -1:
        return options[best_match_index][0]

    # Case 11: Most frequent punctuated letter fallback.
    matches = [m for m in re.findall(r'\b([Α-Ω])[.:\)\'\"(\*+)]', raw) if is_valid(m)]
    if matches:
        return max(matches, key = matches.count)

    return 'No match'


def extract_predictions_for_dataset(
        original_dataset: pandas.DataFrame,
        generated_dataset: pandas.DataFrame) -> list[str]:
    """
    Extracts predicted answer letters for a generated dataset, aligning options
    by 'id' when available and falling back to positional alignment otherwise.
    """
    use_id = 'id' in original_dataset.columns and 'id' in generated_dataset.columns
    if use_id:
        orig_lookup = original_dataset.assign(
            _id_str = original_dataset['id'].astype(str)
        ).set_index('_id_str')

    y_pred = []
    for pos, (_, row) in enumerate(generated_dataset.iterrows()):
        if use_id:
            row_id = str(row['id'])
            if row_id in orig_lookup.index:
                options = orig_lookup.loc[row_id, 'answers']
                if isinstance(options, pandas.Series):
                    options = options.iloc[0]
            else:
                options = original_dataset['answers'].iloc[pos] if pos < len(original_dataset) else ''
        else:
            options = original_dataset['answers'].iloc[pos]

        y_pred.append(extract_letter_from_generated_answer(row['generated_answer'], options))

    return y_pred


def calculate_accuracy_score(original_dataset: pandas.DataFrame, generated_dataset: pandas.DataFrame) -> float:
    """
    Function that calculates the accuracy scores for a dataset.

    Parameters
    -----------
    original_dataset: the dataset containing the gold answers.
    generated_dataset: the dataset containing the model generated answers.

    Returns
    --------
    accuracy: the accuracy score (float).
    """

    y_pred = extract_predictions_for_dataset(original_dataset, generated_dataset)
    y_true = generated_dataset['correct_answer'].to_list()

    accuracy = accuracy_score(y_true, y_pred)
    return accuracy


def calculate_mcnemar(
        original_dataset: pandas.DataFrame, 
        generated_dataset_base: pandas.DataFrame,
        generated_dataset_fine_tuned: pandas.DataFrame) -> float:
    """
    Function that calculates the McNemar binomial test scores 
    between a base and a fine_tuned model for a dataset.

    Parameters
    -----------
    original_dataset: the dataset containing the gold answers.
    generated_dataset_base: the dataset containing the base model's generated answers.
    generated_dataset_fine_tuned: the dataset containing the fine_tuned model's generated answers.

    Returns
    --------
    p_value: the p_value score (float).
    """

    y_base = numpy.array(extract_predictions_for_dataset(original_dataset, generated_dataset_base))
    y_finetuned = numpy.array(extract_predictions_for_dataset(original_dataset, generated_dataset_fine_tuned))
    y_true = numpy.array(generated_dataset_base['correct_answer'].to_list())

    # Create the 2x2 contingency table
    # Row 0: Base correct, Row 1: Base wrong
    # Col 0: FT correct,   Col 1: FT wrong
    
    both_correct = numpy.sum((y_base == y_true) & (y_finetuned == y_true))
    base_correct_ft_wrong = numpy.sum((y_base == y_true) & (y_finetuned != y_true))
    ft_correct_base_wrong = numpy.sum((y_base != y_true) & (y_finetuned == y_true))
    both_wrong = numpy.sum((y_base != y_true) & (y_finetuned != y_true))

    table = [
        [both_correct, base_correct_ft_wrong],
        [ft_correct_base_wrong, both_wrong]
    ]

    # We use Binomial distribution (exact = True).
    if mcnemar is not None:
        p_value = mcnemar(table, exact = True).pvalue
    else:
        n_disc = int(base_correct_ft_wrong + ft_correct_base_wrong)
        if n_disc == 0:
            p_value = 1.0
        else:
            p_value = float(binomtest(int(min(base_correct_ft_wrong, ft_correct_base_wrong)), n_disc, 0.5).pvalue)

    return p_value


def calculate_wilcoxon_signed_rank(
        f1_base_scores: numpy.typing.NDArray,
        f1_fine_tuned_scores: numpy.typing.NDArray) -> float:
    """
    Function runs a Wilcoxon signed-rank test between 
    the BERTScore F1 scores of a base and a fine_tuned model for a dataset.

    Parameters
    -----------
    f1_base_scores: the numpy array containing the f1 scores for the base model.
    f1_fine_tuned_scores: the numpy array containing the f1 scores for the generated model.

    Returns
    --------
    p_value: the p_value score (float).
    """

    # Run the Wilcoxon signed-rank test using the zero method wilcox 
    # to handle the case of these models achieving the same score.
    _, p_value = wilcoxon(f1_base_scores, f1_fine_tuned_scores, zero_method = 'wilcox')

    return p_value


def bootstrap_accuracy_diff(
        original_dataset: pandas.DataFrame, 
        generated_dataset_base: pandas.DataFrame,
        generated_dataset_fine_tuned: pandas.DataFrame,
        random_seed = 42):
    """
    Function that calculates and prints the confidence Intervals.

    Parameters
    -----------
    original_dataset: the dataset containing the gold answers.
    generated_dataset_base: the dataset containing the base model's generated answers.
    generated_dataset_fine_tuned: the dataset containing the fine_tuned model's generated answers.

    Returns
    --------
    None.
    """
    # Set random seed for reproducibility.
    numpy.random.seed(random_seed)

    y_base = numpy.array(extract_predictions_for_dataset(original_dataset, generated_dataset_base))
    y_fine_tuned = numpy.array(extract_predictions_for_dataset(original_dataset, generated_dataset_fine_tuned))
    y_true = numpy.array(generated_dataset_base['correct_answer'].to_list())
    
    n_iterations = 10000
    bootstrap_diffs = []
    n = len(y_true)
    
    # Calculate the accuracies using sklearn.
    acc_base_true = accuracy_score(y_true, y_base)
    acc_fine_tuned_true = accuracy_score(y_true, y_fine_tuned)
    exact_diff = acc_fine_tuned_true - acc_base_true
    
    # Calculate binary 'correct' arrays for faster bootstrapping.
    base_correct = (y_base == y_true).astype(float)
    fine_tuned_correct = (y_fine_tuned == y_true).astype(float)
     
    # Run bootstrap strictly for the Confidence Interval.
    for _ in range(n_iterations):
        # Sample with replacement.
        indices = numpy.random.choice(numpy.arange(n), size = n, replace = True)
        
        acc_base_boot = numpy.mean(base_correct[indices])
        acc_ft_boot = numpy.mean(fine_tuned_correct[indices])
        
        bootstrap_diffs.append(acc_ft_boot - acc_base_boot)
    
    # Calculate 95% Confidence Interval.
    lower = numpy.percentile(bootstrap_diffs, 2.5)
    upper = numpy.percentile(bootstrap_diffs, 97.5)
    
    # Print results.
    print(f'Base Accuracy: {acc_base_true * 100:.2f}%')
    print(f'Fine-Tuning Accuracy: {acc_fine_tuned_true * 100:.2f}%')
    print(f'Exact Improvement: {exact_diff * 100:.2f}%')
    print(f'95% CI: [{lower * 100:.2f}%, {upper * 100:.2f}%]')
    
    if lower > 0:
        print('Significant: The entire confidence interval is above zero.')
    else:
        print('Not significant: The interval includes zero or negative values.')

    return


def calculate_bootstrap_bertscore(
        f1_base_scores: numpy.typing.NDArray,
        f1_fine_tuned_scores: numpy.typing.NDArray,
        random_seed: int = 42):
    """
    Performs bootstrap resampling to test if the fine-tuned model is 
    significantly better than the base model on open-ended QA tasks
    using BERTScore.

    Parameters
    -----------    
    f1_base_scores: the numpy array containing the f1 scores for the base model.
    f1_fine_tuned_scores: the numpy array containing the f1 scores for the generated model.
    
    Returns
    --------
    None.
    """
    # Set random seed for reproducibility.
    numpy.random.seed(random_seed)

    # Calculate the actual observed difference in means.
    mean_base = numpy.mean(f1_base_scores)
    mean_ft = numpy.mean(f1_fine_tuned_scores)
    exact_diff = mean_ft - mean_base

    # Bootstrap Resampling.
    bootstrap_differences = []
    n_iterations = 10000
    n = len(f1_base_scores)

    for _ in range(n_iterations):
        # Sample indices with replacement.
        indices = numpy.random.choice(n, size = n, replace = True)
        
        # Calculate means on this resampled dataset.
        boot_mean_base = numpy.mean(f1_base_scores[indices])
        boot_mean_ft = numpy.mean(f1_fine_tuned_scores[indices])
        
        # Track the difference for the confidence interval.
        boot_diff = boot_mean_ft - boot_mean_base
        bootstrap_differences.append(boot_diff)
    
    # Calculate 95% Confidence Interval for the difference in means.
    lower = numpy.percentile(bootstrap_differences, 2.5)
    upper = numpy.percentile(bootstrap_differences, 97.5)

    # Print results.
    print(f'Base BERTScore: {mean_base * 100:.2f}%')
    print(f'Fine-Tuning BERTScore: {mean_ft * 100:.2f}%')
    print(f'Exact Improvement: {exact_diff * 100:.2f}%')
    print(f'95% CI: [{lower * 100:.2f}%, {upper * 100:.2f}%]')
    
    if lower > 0:
        print('Significant: The entire confidence interval is above zero.')
    else:
        print('Not significant: The interval includes zero or negative values.')

    return
