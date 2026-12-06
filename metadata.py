"""Functions to dock the metadata used for the test datasets."""

def _get_order(data):
    order = []
    if "adult" in data:
        order = [
            'age', 'workclass', 'fnlwgt', 'education', 'educationnum',
            'maritalstatus', 'occupation', 'relationship', 'race', 'sex',
            'capitalgain', 'capitalloss', 'hoursperweek', 'nativecountry', 'income'
        ]
    elif "abalone" in data:
        order = [
            'sex', 'length', 'diameter', 'height', 'whole_weight', 'shucked_weight', 'viscera_weight', 'shell_weight', 'rings'
        ]
    elif "tax" in data:
        order = [
            'AreaCode', 'State', 'HasChild', 'MaritalStatus', 'Salary',
            'Rate', 'SingleExemp', 'ChildExemp', 'MarriedExemp', 'Gender'
        ]
    elif "cardio" in data:
        order = [
            'age', 'gender', 'height', 'weight', 'ap_hi', 'ap_lo',
            'cholesterol', 'gluc', 'smoke', 'alco', 'active', 'cardio'
        ]
    elif "diabetes" in data:
        order = [
            'HighBP', 'HighChol', 'CholCheck', 'BMI',
            'Smoker', 'Stroke', 'HeartDiseaseorAttack', 'PhysActivity',
            'Fruits', 'Veggies', 'HvyAlcoholConsump', 'AnyHealthcare',
            'NoDocbcCost', 'GenHlth', 'MentHlth', 'PhysHlth',
            'DiffWalk', 'Income', 'Sex', 'Age', 'Education', 'Diabetes'
        ]
    return order


def _get_bin_info(data):
    bin_info = {}
    if "adult" in data:
        bin_info = {
            "fnlwgt": [[], "bucket", 400, 0],
            "capitalgain": [[0, 99999], "bucket", 200, 0],
            "capitalloss": [[0], "bucket", 200, 0]
        }
    elif "tax" in data:
        bin_info = {
            "Rate": [[0.000000], "bucket", 100, 2]
        }
    elif "cardio" in data:
        bin_info = {
            "ap_hi": [[110, 120, 130, 140, 150], "bucket", 200, 0],
            "age": [[], "bucket", 300, 0],
            "ap_lo": [[70, 80, 90, 100], "bucket", 200, 0],
            "weight": [[], "bucket", 200, 0],
            "height": [[], "bucket", 150, 0],
        }
    return bin_info

def _get_dc_string(data):
    dc_string = ()
    if "adult" in data:
        dc_string = (
            "t1&t2&EQ(t1.education,t2.education)&IQ(t1.educationnum,t2.educationnum)",
            "t1&t2&LT(t1.capitalgain,t2.capitalgain)&LT(t1.capitalloss,t2.capitalloss)"
        )
    elif "tax" in data:
        dc_string = (
            "t1&t2&EQ(t1.AreaCode,t2.AreaCode)&IQ(t1.State,t2.State)",
            "t1&t2&EQ(t1.State,t2.State)&EQ(t1.HasChild,t2.HasChild)&IQ(t1.ChildExemp,t2.ChildExemp)",
            "t1&t2&EQ(t1.State,t2.State)&EQ(t1.MaritalStatus,t2.MaritalStatus)&IQ(t1.SingleExemp,t2.SingleExemp)",
            "t1&t2&EQ(t1.State,t2.State)&GT(t1.Salary,t2.Salary)&LT(t1.Rate,t2.Rate)"
        )
    return dc_string

def _get_targets(data):
    target_attrs = []
    pos_values = []
    if "adult" in data:
        target_attrs = [
            'income', 'sex', 'maritalstatus', 'education', 'age', 'workclass', 'educationnum',
            'occupation', 'relationship', 'race', 'capitalgain', 'capitalloss', 'hoursperweek', 'nativecountry'
        ]
        pos_values = [
            ['<=50k'], ['male'], ['married-civ-spouse'], ['hs-grad', 'some-college'], [40, 100], ['private'], [9, 10],
            ['prof-specialty', 'craft-repair', 'exec-managerial', 'admin-clerical'], ['husband'], ['white'],
            [0, 1000], [0, 1000], [40, 40], ['united-states']
        ]
    return target_attrs, pos_values

def _get_original_data(dataset_name):
    path =  ""
    if "adult_100" in dataset_name:
        path = "test_data/adult_100.csv"
    elif dataset_name in ("abalone", "tax", "adult", "cardio", "diabetes"):
        path = f"data/{dataset_name}.csv"
    return path
