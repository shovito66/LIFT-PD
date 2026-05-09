import numpy as np
import pandas as pd
import os


def load_tdcsfog_data(base_path):

    tdcsfog_list = []  # List to store each DataFrame
    for root, dirs, files in os.walk(base_path):
        for name in files:
            if name.endswith(".csv"):
                f = os.path.join(root, name)
                df = pd.read_csv(f)
                file_name = name.split('.')[0]
                df['file'] = file_name
                tdcsfog_list.append(df)
    return tdcsfog_list


def filter_tdcsfog_data(tdcsfog_list):
    tdcsfog = pd.concat(tdcsfog_list, axis=0)
    grouped_sum = tdcsfog.groupby('file')[['StartHesitation', 'Turn', 'Walking']].sum()
    # Find the files where the total sum across all three columns is zero
    files_not_meeting_condition = grouped_sum[grouped_sum.sum(axis=1) == 0].index.tolist()
    tdcsfog_filtered = tdcsfog[~tdcsfog['file'].isin(files_not_meeting_condition)]
    return tdcsfog_filtered


def merge_tdcsfog_with_meta(tdcsfog_filtered, tdcs_meta_path):
    # tdcs_meta_path => tdcs_meta_path = "/Users/shovitosoumma/Dropbox (ASU)/EMIL/SBS-PD/data/FOG data/tlvmc-parkinsons-freezing-gait-prediction/tdcsfog_metadata.csv"
    tdcsfog_meta = pd.read_csv(tdcs_meta_path)
    df_tdcs_meta_combined = tdcsfog_meta.merge(tdcsfog_filtered, how='inner', left_on='Id', right_on='file')

    conditions = [
        (df_tdcs_meta_combined['StartHesitation'] == 1),
        (df_tdcs_meta_combined['Turn'] == 1),
        (df_tdcs_meta_combined['Walking'] == 1)
    ]
    choices = ['StartHesitation', 'Turn', 'Walking']
    df_tdcs_meta_combined['event'] = np.select(conditions, choices, default='Normal')
    df_tdcs_meta_combined['event_binary'] = np.select(conditions, choices, default='Normal')

    # replace Normal with 0, StartHesitation with 1, Turn with 1, Walking with 1
    df_tdcs_meta_combined['event_binary'] = df_tdcs_meta_combined['event_binary'].replace(
        {'Normal': 0, 'StartHesitation': 1, 'Turn': 1, 'Walking': 1}
    )

    # Medication column replace on with 1 and off with 0 in df_tdcs_meta_combined
    df_tdcs_meta_combined['Medication'] = df_tdcs_meta_combined['Medication'].replace({'off': 0, 'on': 1})
    return df_tdcs_meta_combined


def merge_with_subjects(df_tdcs_meta_combined, root_dir):
    df_subjects = pd.read_csv(os.path.join(root_dir, 'subjects.csv'))
    one_hot_sex = pd.get_dummies(df_subjects['Sex'])
    one_hot_sex.columns = ['Sex_M', 'Sex_F']
    one_hot_sex['Sex_M'] = one_hot_sex['Sex_M'].astype(int)  # Convert boolean True/False to integer 1/0
    one_hot_sex['Sex_F'] = one_hot_sex['Sex_F'].astype(int)  # Convert boolean True/False to integer 1/0
    df_subjects = df_subjects.join(one_hot_sex).drop('Sex', axis=1)

    rows_with_nan = df_subjects[df_subjects['Visit'].isna()]
    new_rows = []  # List to collect new rows
    # Iterate over rows with NaN in 'Visit'
    for index, row in rows_with_nan.iterrows():
        for i in range(1, 5):
            new_row = row.copy()
            new_row['Visit'] = i
            new_rows.append(new_row)
    df_new_rows = pd.DataFrame(new_rows)
    df_subjects = pd.concat([df_subjects, df_new_rows],
                            ignore_index=True)  # Append these new rows to the original DataFrame
    df_subjects.dropna(subset=['Visit'], inplace=True)
    df_subjects['UPDRSIII_Off'].fillna(df_subjects['UPDRSIII_Off'].mean(), inplace=True)
    females_age67 = df_subjects[(df_subjects['Age'] == 67) & (df_subjects['Subject'] != '194d1d')]
    df_subjects['UPDRSIII_On'].fillna(females_age67['UPDRSIII_On'].mean(), inplace=True)

    df_tdcs_full = df_tdcs_meta_combined.merge(df_subjects, how='inner', left_on=['Subject', 'Visit'],
                                               right_on=['Subject', 'Visit'])
    df_tdcs_full['AccV'] = df_tdcs_full['AccV'] + 9.80665
    return df_tdcs_full


def dataloader_pipeline(base_path_tdcs, tdcs_meta_path, root_dir):
    tdcsfog_list = load_tdcsfog_data(base_path_tdcs)
    # print(tdcsfog_list)
    tdcsfog_filtered = filter_tdcsfog_data(tdcsfog_list)
    df_tdcs_meta_combined = merge_tdcsfog_with_meta(tdcsfog_filtered, tdcs_meta_path)
    df_tdcs_full = merge_with_subjects(df_tdcs_meta_combined, root_dir)
    return df_tdcs_full
