from learned_conditions import add_condition as add_learned_condition
from learned_conditions import get_learned_conditions
from learned_medical_data import add_medical_data as add_learned_medical_data
from learned_medical_data import get_learned_medical_data
from learned_medical_data import load_data
from utils import normalize_condition



def load_conditions():
    return get_learned_conditions()



def add_condition(condition):
    add_learned_condition(condition)



def load_medical_data():
    return load_data()



def add_medical_data(condition, description, severity, treatment):
    add_learned_medical_data(condition, description, severity, treatment)



def get_medical_info(condition):
    return get_learned_medical_data(normalize_condition(condition))
