import pandas as pd
from scipy.stats import ttest_rel

# Metrics for LIFT-PD and Supervised from the table
# Groups: Severe, Mild, Female, Male, Old, Mid-age, Med On, Med Off, Rand1, Rand2

if __name__ == '__main__':

    # Define the performance metrics for LIFT-PD and the supervised model
    metrics = {
        'Precision': ([0.71, 0.78, 0.78, 0.71, 0.80, 0.70, 0.82, 0.78, 0.66, 0.82],
                      [0.70, 0.78, 0.67, 0.74, 0.75, 0.66, 0.78, 0.70, 0.61, 0.77]),

        'Recall': ([0.81, 0.81, 0.75, 0.67, 0.71, 0.80, 0.79, 0.80, 0.82, 0.86],
                   [0.79, 0.81, 0.77, 0.64, 0.71, 0.79, 0.72, 0.74, 0.82, 0.86]),

        'F1': ([0.75, 0.80, 0.76, 0.69, 0.75, 0.74, 0.81, 0.79, 0.73, 0.84],
               [0.74, 0.79, 0.72, 0.68, 0.74, 0.72, 0.75, 0.72, 0.70, 0.81]),

        'Specificity': ([0.79, 0.85, 0.84, 0.83, 0.86, 0.82, 0.84, 0.79, 0.81, 0.83],
                        [0.79, 0.84, 0.71, 0.86, 0.82, 0.79, 0.82, 0.72, 0.75, 0.78]),
        'Accuracy': ([0.80, 0.83, 0.80, 0.77, 0.80, 0.81, 0.86, 0.82, 0.81, 0.84],
                     [0.79, 0.83, 0.77, 0.77, 0.78, 0.79, 0.81, 0.78, 0.77, 0.82])
    }

    # Perform paired t-tests
    results = {metric: ttest_rel(values[0], values[1]) for metric, values in metrics.items()}

    # Convert results to a DataFrame for easy display
    results_df = pd.DataFrame.from_dict(results, orient='index', columns=['t-statistic', 'p-value'])

    print(results_df)



