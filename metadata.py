"""Functions to dock the metadata used for the test datasets."""

def _get_order(data):
    order = []
    if "adult" in data:
        order = [
            'age', 'workclass', 'fnlwgt', 'education', 'educationnum', 
            'maritalstatus', 'occupation', 'relationship', 'race', 'sex', 
            'capitalgain', 'capitalloss', 'hoursperweek', 'nativecountry', 'income'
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
    return bin_info

def _get_dc_string(data):
    dc_string = ()
    if "adult" in data:
        dc_string = (
            "t1&t2&EQ(t1.education,t2.education)&IQ(t1.educationnum,t2.educationnum)",
            "t1&t2&LT(t1.capitalgain,t2.capitalgain)&LT(t1.capitalloss,t2.capitalloss)"
        )
    return dc_string

def _get_original_data(dataset_name):
    path =  ""
    if "adult" in dataset_name:
        path = "test_data/adult_100.csv"
    return path