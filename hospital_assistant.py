import warnings
from dotenv import load_dotenv
warnings.filterwarnings('ignore')
load_dotenv(override=True)



from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from langgraph.graph import add_messages
    # Initialize LLM
llm= ChatGroq(model="gemma2-9b-it", temperature= 0)

from langchain.prompts import ChatPromptTemplate
from typing import Optional, Dict, Any

class PatientIntake(BaseModel):
    patient_issue: str = Field(description="Brief description of the patient's main health concern")
    symptoms: Optional[str] =Field(default=None,description="Symptomps shown in patient")
    height_cm: Optional[float] = Field(default=None,description="Patient's height in centimeters")
    weight_kg: Optional[float] = Field(default=None,description="Patient's weight in kilograms")
    systolic_bp: Optional[int] = Field(default=None,description="Systolic BP value")
    diastolic_bp: Optional[int] = Field(default=None,description="Diastolic BP value")
    temperature: Optional[float] = Field(default=None,description="Body temperature in Celsius")
    nurse_intake: Optional[Dict[str, Any]] = None
    pulse: Optional[int] = Field(default=None, description="Pulse rate in beats per minute")
    Name: Optional[str] = Field(default=None, description = "Name of the patient")
    Age: Optional[int]= Field(default=None,description="Age of the patient")
    Gender: Optional[str]= Field(default=None,description="Gender")
    Dietary_Preferences: Optional[str]= Field(default=None,description="Preferences for diet")
    Health_Goals: Optional[str]= Field(default=None,description="Health goals") 
    Fitness_Level: Optional[str] = None
    Available_Time_minute: Optional[int] = None
    Medical_Conditions: Optional[str] = None
    intake_completed: Optional[bool] = None

    #Agent outputs
    symptom_result: Optional[str] = None
    emergency_flag: Optional[bool] = None
    vital_signs_eval: Optional[str] = None
    final_summary1: Optional[str] = None
    nutrition_advice: Optional[str]=None
    exercise_planner: Optional[str]=None
    final_summary2: Optional[str] = None
    full_report: Optional[str] = None

llm = ChatGroq(model="gemma2-9b-it", temperature=0)

from langgraph.types import Command
structured_llm_nurse_intake = llm.with_structured_output(PatientIntake)

intake_system = """You are a virtual nurse assistant.
Your task is to ask the patient about:
1. Their Name
2. Their main health concern
3. Their height (cm)
4. Their weight (kg)
5. Their blood pressure (systolic/diastolic)
6. Their temperature (Celsius)
7. Their Pulse
8. Their Age
9. Their Gender 
Return the details in the structured format.
"""

input_prompt = ChatPromptTemplate.from_messages(
    [("system", intake_system), ("human","{patient_response}")]
)
 
nurse_agent = input_prompt | structured_llm_nurse_intake

def assistant_nurse_node(state: PatientIntake) -> Command:
    # Check if intake has already been completed
    if getattr(state, "intake_completed", False):
        # Route based on summaries
        if state.final_summary1 is None:
            print("Assistant Nurse: Intake already completed, sending to Supervisor1...")
            return Command(update=state, goto="supervisor1")
        elif state.final_summary2 is None:
            print("Assistant Nurse: Intake already completed, sending to Supervisor2...")
            return Command(update=state, goto="supervisor2")
        else:
            print("Assistant Nurse: Intake completed, sending to Final Report...")
            return Command(update=state, goto="final_report")

    # First-time intake: call the LLM once
    updated_state: PatientIntake = nurse_agent.invoke({"patient_response": state.patient_issue})

    # Mark intake as completed
    updated_state.intake_completed = True

    # Route based on summaries
    if updated_state.final_summary1 is None:
        print("Assistant Nurse: Intake recorded, sending to Supervisor1...")
        return Command(update=updated_state, goto="supervisor1")
    elif updated_state.final_summary2 is None:
        print("Assistant Nurse: Intake recorded, sending to Supervisor2...")
        return Command(update=updated_state, goto="supervisor2")
    else:
        print("Assistant Nurse: Intake recorded, sending to Final Report...")
        return Command(update=updated_state, goto="final_report")

def final_report_node(state: PatientIntake) -> Command:
    report_prompt = f"""
    You are a medical assistant generating a structured patient report.

    Format the report into clearly labeled sessions with headings.

    Session 1: Patient Details
    - Name: {state.Name}
    - Age: {state.Age}
    - Gender: {state.Gender}
    - Systolic BP: {state.systolic_bp}
    - Weight (kg): {state.weight_kg}
    - Pulse: {state.pulse}
    - Known Medical Conditions: {state.Medical_Conditions}

    Session 2: Symptom and Vital Signs Analysis
    Summarize in 3–4 sentences: {state.final_summary1}

    Session 3: Nutrition Advice and Exercise Planner
    Summarize in 3–4 sentences: {state.final_summary2}

    Session 4: Medicinal Recommendations
    Based on the above, provide safe, general medicinal suggestions 
    (e.g., over-the-counter options, hydration, rest, or when to seek a doctor).
    Avoid prescribing specific prescription drugs unless they are standard OTC.
    """

    report_result = llm.invoke(report_prompt)
    full_report = report_result.content.strip()

    print("\n===== Final Patient Report =====\n")
    print(full_report)

    # Save to text file
    filename = "final_patient_report.txt"
    with open(filename, "w", encoding="utf-8") as f:
        f.write(full_report)
    print(f"Report saved to {filename}")

    return Command(update=state.copy(update={"full_report": full_report}), goto="__end__")


def general_symptom_checker_node(state: PatientIntake)-> PatientIntake:
    symptoms = state.patient_issue
    temperature = state.temperature
    systolic_bp = state.systolic_bp
    diastolic_bp = state.diastolic_bp
    nurse_intake=state.nurse_intake

    prompt = f"""
    You are a medical assistant. Based on the symptoms provided,
    give a short possible condition in simple language.

    Symptoms: {symptoms}
    Temperature: {temperature}
    Systolic_bp: {systolic_bp}
    Diastolic_bp: {diastolic_bp}
    What Nurse assistant said : {nurse_intake}

    Respond with only the possible condition.
    """
    response = llm.invoke(prompt)
    result_text = response.content.strip()

    emergency_flag = (
        (temperature is not None and temperature > 39) or
        (systolic_bp is not None and systolic_bp > 180) or
        (diastolic_bp is not None and diastolic_bp > 120)
    )

    # Updating in a LangGraph node
    return state.copy(update={
        "symptom_result": result_text,
        "emergency_flag": emergency_flag
    })


def vital_signs_evaluator_node(state: PatientIntake) -> PatientIntake:
    prompt = f"""
    You are a medical assistant. Evaluate the vital signs and mention any abnormalities.

    Temperature: {state.temperature}
    Systolic BP: {state.systolic_bp}
    Diastolic BP: {state.diastolic_bp}
    Pulse: {state.nurse_intake.get('pulse') if state.nurse_intake else 'not provided'}

    Respond with a short summary of abnormal signs.
    """
    response = llm.invoke(prompt)
    result_text = response.content.strip()
    # Updating in a LangGraph node
    return state.copy(update={
        "vital_signs_eval": result_text
    })



from langgraph.graph import StateGraph, END
from langgraph.types import Command
from typing_extensions import Literal

# ---- Supervisor Logic ----
def supervisor_node1(state: PatientIntake) -> Command[
    Literal["symptom_checker", "vital_signs", "Assistant_nurse"]
]:
    
    # Route to symptom checker if result missing
    if not state.symptom_result:
        return Command(goto="symptom_checker")

    # Route to vitals evaluator if result missing
    if not state.vital_signs_eval:
        return Command(goto="vital_signs")

    # If both results exist, summarize
    combined_prompt = f"""
    Symptom Checker Result:
    {state.symptom_result}

    Vital Signs Evaluation:
    {state.vital_signs_eval}

    Your task:
    1. Summarize the patient’s key symptoms and vital sign concerns.
    2. Identify any lifestyle restrictions or special considerations.
    3. Keep it concise and professional (3-5 sentences).
    4. Avoid medical diagnosis — focus on relevant health context for diet and exercise planning.
    """

    summary = llm.invoke(combined_prompt).content.strip()

    return Command(update={"final_summary1": summary}, goto="Assistant_nurse")




def nutrition_advisor_node(state: PatientIntake)-> PatientIntake:
    if not state.Dietary_Preferences:
        state.Dietary_Preferences = input("Please enter your dietary preferences: ")
    if not state.Health_Goals:
        state.Health_Goals = input("Please enter your health goals: ")

    prompt = f"""
    You are a nutrition advisor. Based on the following information,
    provide simple, practical dietary advice.

    Age: {state.Age}
    Gender: {state.Gender}
    Dietary Preferences: {state.Dietary_Preferences}
    Health Goals: {state.Health_Goals}

    Respond with a short nutrition plan or tips.
    """
    response = llm.invoke(prompt)
    result_text = response.content.strip()

    return state.copy(update={
        "nutrition_advice": result_text
    })

def exercise_wellness_planner_node(state: PatientIntake)-> PatientIntake:
    if not state.Fitness_Level:
        state.Fitness_Level= input("Enter whether you are a Beginner, Intermediate, Advanced or Athlete: ")
    if not state.Available_Time_minute:
        state.Available_Time_minute=input("Enter available time in minute: ")
    if not state.Medical_Conditions:
        state.Medical_Conditions= input("Enter whether you have any specific medical conditions: ")

    prompt = f"""
    You are a fitness and wellness planner. Based on the information below,
    create a simple exercise plan and wellness tips.

    Age: {state.Age}
    Fitness Level: {state.Fitness_Level}
    Available Time (minutes per day): {state.Available_Time_minute}
    Medical Conditions: {state.Medical_Conditions}

    Respond with a concise wellness plan.
    """
    response = llm.invoke(prompt)
    result_text= response.content.strip()
    return state.copy(update={
            "exercise_planner": result_text
        })

# ---- Supervisor Logic ----
def supervisor_node2(state: PatientIntake) -> Command[
    Literal["nutrition_advisor", "Wellness_planner", "Assistant_nurse"]
]:
    

    # Route to symptom checker if result missing
    if not state.nutrition_advice:
        return Command(goto="nutrition_advisor")

    # Route to vitals evaluator if result missing
    if not state.exercise_planner:
        return Command(goto="Wellness_planner")

    # If both results exist, summarize
    combined_prompt = f"""
    You are a wellness coach.

    Based on the following:

    Symptom Checker Result:
    {state.nutrition_advice}

    Vital Signs Evaluation:
    {state.exercise_planner}

    Please provide:
    1. A detailed nutrition advice plan tailored to the findings.
    2. A practical exercise planner suitable for the user's condition.
    Keep it concise, safe, and easy to follow.
    """
    summary = llm.invoke(combined_prompt).content.strip()
    

    return Command(update={"final_summary2": summary}, goto="Assistant_nurse")



combined_graph = StateGraph(PatientIntake)

#add nodes from graph 1
combined_graph.add_node("Assistant_nurse", assistant_nurse_node)
combined_graph.add_node("symptom_checker", general_symptom_checker_node)
combined_graph.add_node("vital_signs", vital_signs_evaluator_node)
combined_graph.add_node("supervisor1", supervisor_node1)
combined_graph.add_node("final_report", final_report_node)

#add nodes from graph2
combined_graph.add_node("nutrition_advisor", nutrition_advisor_node)
combined_graph.add_node("Wellness_planner", exercise_wellness_planner_node)
combined_graph.add_node("supervisor2", supervisor_node2)

#set entry point as Assistant nurse
combined_graph.set_entry_point("Assistant_nurse")

# Connect graph1 edges
combined_graph.add_edge("symptom_checker", "supervisor1")
combined_graph.add_edge("vital_signs", "supervisor1")

# Connect graph2 edges
combined_graph.add_edge("nutrition_advisor", "supervisor2")
combined_graph.add_edge("Wellness_planner", "supervisor2")

app_combined = combined_graph.compile()


# Start with an empty state
initial_state = PatientIntake(
    patient_issue="My name is Raju, a 52-year-old female experiencing severe chest pain and shortness of breath that started suddenly this morning, along with mild sweating. My height is 162 cm, I weigh 70 kg, my blood pressure is 160 over 100, my temperature is 38.1°C, and my pulse is 110 beats per minute."
)

# Run the graph
app_combined.invoke(initial_state)
