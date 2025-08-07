"""
Knowledge Base Simulator for Pharmacy LLM Agent
Simulates a pharmaceutical knowledge base with drug information, interactions, and treatment guidelines.
"""

import json
import re
from typing import Dict, List, Optional, Any


class KnowledgeBaseSimulator:
    """
    Simulates a comprehensive pharmaceutical knowledge base.
    This class provides mock data and methods to simulate real-world pharmacy databases.
    """
    
    def __init__(self):
        """Initialize the knowledge base with comprehensive drug data."""
        self.drug_data = {
            "Metformin": {
                "generic_name": "Metformin",
                "brand_names": ["Glucophage", "Fortamet", "Glumetza"],
                "drug_class": "Biguanide",
                "uses": "Treatment of type 2 diabetes mellitus, particularly in overweight patients. Also used off-label for PCOS and prediabetes.",
                "mechanism": "Decreases hepatic glucose production, decreases intestinal absorption of glucose, and improves insulin sensitivity.",
                "side_effects": {
                    "common": ["Nausea", "Diarrhea", "Stomach upset", "Metallic taste", "Loss of appetite"],
                    "serious": ["Lactic acidosis (rare)", "Vitamin B12 deficiency with long-term use"],
                    "frequency": "GI side effects occur in 20-30% of patients initially"
                },
                "dosage": {
                    "initial": "500 mg twice daily or 850 mg once daily with meals",
                    "maintenance": "500-2000 mg daily in divided doses",
                    "maximum": "2550 mg daily",
                    "elderly": "Start with lower doses due to decreased kidney function"
                },
                "contraindications": [
                    "Severe kidney disease (eGFR < 30 mL/min/1.73m²)",
                    "Metabolic acidosis",
                    "Diabetic ketoacidosis",
                    "Severe liver disease",
                    "Heart failure requiring pharmacologic treatment"
                ],
                "warnings": [
                    "Risk of lactic acidosis",
                    "Discontinue before contrast procedures",
                    "Monitor kidney function regularly"
                ],
                "pregnancy_category": "B"
            },
            "Lisinopril": {
                "generic_name": "Lisinopril",
                "brand_names": ["Prinivil", "Zestril"],
                "drug_class": "ACE Inhibitor",
                "uses": "Treatment of hypertension, heart failure, and post-myocardial infarction. Diabetic nephropathy protection.",
                "mechanism": "Inhibits angiotensin-converting enzyme, reducing angiotensin II formation and aldosterone secretion.",
                "side_effects": {
                    "common": ["Dry cough (10-15%)", "Dizziness", "Fatigue", "Headache", "Hyperkalemia"],
                    "serious": ["Angioedema", "Severe hypotension", "Acute kidney injury"],
                    "frequency": "Cough is the most common reason for discontinuation"
                },
                "dosage": {
                    "hypertension": "Initial: 10 mg once daily, Maintenance: 20-40 mg once daily",
                    "heart_failure": "Initial: 5 mg once daily, Target: 20-35 mg once daily",
                    "post_mi": "Initial: 5 mg within 24 hours, then 5-10 mg daily",
                    "elderly": "Start with 2.5-5 mg daily"
                },
                "contraindications": [
                    "History of angioedema",
                    "Pregnancy",
                    "Bilateral renal artery stenosis",
                    "Hyperkalemia"
                ],
                "warnings": [
                    "Monitor kidney function and potassium",
                    "Risk of angioedema",
                    "Avoid in pregnancy"
                ],
                "pregnancy_category": "D"
            },
            "Amlodipine": {
                "generic_name": "Amlodipine",
                "brand_names": ["Norvasc"],
                "drug_class": "Calcium Channel Blocker (Dihydropyridine)",
                "uses": "Treatment of hypertension and chronic stable angina. Can be used alone or in combination.",
                "mechanism": "Blocks L-type calcium channels in vascular smooth muscle and cardiac muscle.",
                "side_effects": {
                    "common": ["Peripheral edema", "Dizziness", "Flushing", "Fatigue", "Palpitations"],
                    "serious": ["Severe hypotension", "Worsening angina"],
                    "frequency": "Edema occurs in 7-10% of patients"
                },
                "dosage": {
                    "hypertension": "Initial: 5 mg once daily, Maximum: 10 mg once daily",
                    "angina": "5-10 mg once daily",
                    "elderly": "Initial: 2.5 mg once daily"
                },
                "contraindications": [
                    "Severe aortic stenosis",
                    "Cardiogenic shock",
                    "Severe hypotension"
                ],
                "warnings": [
                    "May worsen heart failure",
                    "Gradual dose reduction recommended"
                ],
                "pregnancy_category": "C"
            },
            "Atorvastatin": {
                "generic_name": "Atorvastatin",
                "brand_names": ["Lipitor"],
                "drug_class": "HMG-CoA Reductase Inhibitor (Statin)",
                "uses": "Treatment of hypercholesterolemia, mixed dyslipidemia, and cardiovascular disease prevention.",
                "mechanism": "Inhibits HMG-CoA reductase, the rate-limiting enzyme in cholesterol synthesis.",
                "side_effects": {
                    "common": ["Muscle pain", "Headache", "Nausea", "Diarrhea", "Upper respiratory infection"],
                    "serious": ["Rhabdomyolysis", "Liver toxicity", "Diabetes mellitus"],
                    "frequency": "Muscle symptoms occur in 5-10% of patients"
                },
                "dosage": {
                    "initial": "20 mg once daily",
                    "range": "10-80 mg once daily",
                    "high_intensity": "40-80 mg daily for high-risk patients"
                },
                "contraindications": [
                    "Active liver disease",
                    "Pregnancy",
                    "Breastfeeding"
                ],
                "warnings": [
                    "Monitor liver enzymes",
                    "Risk of myopathy and rhabdomyolysis",
                    "May increase blood glucose"
                ],
                "pregnancy_category": "X"
            },
            "Warfarin": {
                "generic_name": "Warfarin",
                "brand_names": ["Coumadin", "Jantoven"],
                "drug_class": "Vitamin K Antagonist",
                "uses": "Anticoagulation for atrial fibrillation, venous thromboembolism, mechanical heart valves.",
                "mechanism": "Inhibits vitamin K-dependent clotting factors (II, VII, IX, X).",
                "side_effects": {
                    "common": ["Bleeding", "Bruising", "Nausea"],
                    "serious": ["Major bleeding", "Intracranial hemorrhage", "Skin necrosis"],
                    "frequency": "Major bleeding risk 1-3% per year"
                },
                "dosage": {
                    "initial": "5-10 mg daily for 2 days, then adjust based on INR",
                    "maintenance": "2-10 mg daily (highly variable)",
                    "target_inr": "2.0-3.0 for most indications, 2.5-3.5 for mechanical valves"
                },
                "contraindications": [
                    "Active bleeding",
                    "Pregnancy",
                    "Severe liver disease",
                    "Recent surgery with bleeding risk"
                ],
                "warnings": [
                    "Requires regular INR monitoring",
                    "Multiple drug and food interactions",
                    "Teratogenic"
                ],
                "pregnancy_category": "X"
            }
        }
        
        self.interactions_data = {
            ("Metformin", "Lisinopril"): {
                "severity": "Moderate",
                "mechanism": "Both drugs can affect kidney function",
                "clinical_effect": "Increased risk of lactic acidosis in patients with kidney impairment",
                "management": "Monitor kidney function closely, especially in elderly patients"
            },
            ("Metformin", "Warfarin"): {
                "severity": "Minor",
                "mechanism": "Metformin may enhance anticoagulant effect",
                "clinical_effect": "Possible increased bleeding risk",
                "management": "Monitor INR more frequently when starting or stopping metformin"
            },
            ("Lisinopril", "Atorvastatin"): {
                "severity": "Minor",
                "mechanism": "No significant pharmacokinetic interaction",
                "clinical_effect": "Generally safe combination",
                "management": "No specific monitoring required beyond individual drug monitoring"
            },
            ("Amlodipine", "Atorvastatin"): {
                "severity": "Moderate",
                "mechanism": "Amlodipine inhibits CYP3A4, increasing atorvastatin levels",
                "clinical_effect": "Increased risk of myopathy and rhabdomyolysis",
                "management": "Consider lower atorvastatin dose, monitor for muscle symptoms"
            },
            ("Warfarin", "Atorvastatin"): {
                "severity": "Moderate",
                "mechanism": "Atorvastatin may enhance anticoagulant effect",
                "clinical_effect": "Increased bleeding risk",
                "management": "Monitor INR closely when starting, stopping, or changing atorvastatin dose"
            }
        }
        
        self.condition_treatments = {
            "Hypertension": {
                "first_line": ["Lisinopril", "Amlodipine", "Hydrochlorothiazide", "Chlorthalidone"],
                "second_line": ["Beta-blockers", "ARBs", "Additional diuretics"],
                "combination_therapy": "Often required for BP control",
                "lifestyle": "Diet, exercise, weight loss, sodium restriction"
            },
            "Type 2 Diabetes": {
                "first_line": ["Metformin"],
                "second_line": ["Sulfonylureas", "DPP-4 inhibitors", "GLP-1 agonists", "SGLT-2 inhibitors"],
                "insulin": "When oral agents insufficient",
                "lifestyle": "Diet, exercise, weight management"
            },
            "Hypercholesterolemia": {
                "first_line": ["Atorvastatin", "Simvastatin", "Rosuvastatin"],
                "second_line": ["Ezetimibe", "PCSK9 inhibitors", "Bile acid sequestrants"],
                "lifestyle": "Low saturated fat diet, exercise"
            },
            "Atrial Fibrillation": {
                "anticoagulation": ["Warfarin", "Apixaban", "Rivaroxaban", "Dabigatran"],
                "rate_control": ["Beta-blockers", "Calcium channel blockers", "Digoxin"],
                "rhythm_control": ["Amiodarone", "Flecainide", "Propafenone"]
            },
            "Heart Failure": {
                "ace_inhibitors": ["Lisinopril", "Enalapril", "Captopril"],
                "beta_blockers": ["Metoprolol", "Carvedilol", "Bisoprolol"],
                "diuretics": ["Furosemide", "Hydrochlorothiazide"],
                "aldosterone_antagonists": ["Spironolactone", "Eplerenone"]
            }
        }
        
        self.dosage_rules = {
            "age_adjustments": {
                "elderly": "Start with lower doses, slower titration",
                "pediatric": "Weight-based dosing, limited data for many drugs"
            },
            "renal_adjustments": {
                "mild_impairment": "Monitor closely, may need dose reduction",
                "moderate_impairment": "Dose reduction often required",
                "severe_impairment": "Significant dose reduction or avoid"
            },
            "hepatic_adjustments": {
                "mild_impairment": "Monitor closely",
                "moderate_impairment": "Dose reduction often required",
                "severe_impairment": "Avoid hepatically metabolized drugs"
            }
        }

    def get_drug_info(self, drug_name: str) -> str:
        """
        Retrieve comprehensive information about a specific drug.
        
        Args:
            drug_name (str): The name of the drug to search for
            
        Returns:
            str: Formatted drug information or error message
        """
        # Normalize drug name for case-insensitive search
        drug_name_normalized = drug_name.strip().title()
        
        # Search by generic name or brand name
        drug_info = None
        for generic, info in self.drug_data.items():
            if (generic.lower() == drug_name.lower() or 
                drug_name_normalized in info.get("brand_names", [])):
                drug_info = info
                break
        
        if not drug_info:
            return f"No information found for '{drug_name}'. Available drugs: {', '.join(self.drug_data.keys())}"
        
        # Format comprehensive drug information
        result = f"""
**Drug Information for {drug_info['generic_name']}**

**Brand Names:** {', '.join(drug_info.get('brand_names', []))}
**Drug Class:** {drug_info.get('drug_class', 'Not specified')}

**Uses:** {drug_info.get('uses', 'Not specified')}

**Mechanism of Action:** {drug_info.get('mechanism', 'Not specified')}

**Side Effects:**
- Common: {', '.join(drug_info.get('side_effects', {}).get('common', []))}
- Serious: {', '.join(drug_info.get('side_effects', {}).get('serious', []))}
- Frequency: {drug_info.get('side_effects', {}).get('frequency', 'Not specified')}

**Dosage Information:**
{self._format_dosage(drug_info.get('dosage', {}))}

**Contraindications:** {', '.join(drug_info.get('contraindications', []))}

**Warnings:** {', '.join(drug_info.get('warnings', []))}

**Pregnancy Category:** {drug_info.get('pregnancy_category', 'Not specified')}
        """.strip()
        
        return result

    def _format_dosage(self, dosage_info: Dict[str, Any]) -> str:
        """Format dosage information for display."""
        if not dosage_info:
            return "Not specified"
        
        formatted = []
        for indication, dose in dosage_info.items():
            formatted.append(f"- {indication.replace('_', ' ').title()}: {dose}")
        
        return '\n'.join(formatted)

    def check_drug_interaction(self, drug1: str, drug2: str) -> str:
        """
        Check for interactions between two drugs.
        
        Args:
            drug1 (str): First drug name
            drug2 (str): Second drug name
            
        Returns:
            str: Interaction information or no interaction message
        """
        # Normalize drug names
        drug1_norm = drug1.strip().title()
        drug2_norm = drug2.strip().title()
        
        # Check both directions for interaction
        interaction = (self.interactions_data.get((drug1_norm, drug2_norm)) or 
                      self.interactions_data.get((drug2_norm, drug1_norm)))
        
        if interaction:
            return f"""
**Drug Interaction: {drug1_norm} and {drug2_norm}**

**Severity:** {interaction['severity']}
**Mechanism:** {interaction['mechanism']}
**Clinical Effect:** {interaction['clinical_effect']}
**Management:** {interaction['management']}
            """.strip()
        
        return f"No significant interaction found between {drug1_norm} and {drug2_norm}. However, always consult current drug interaction databases for the most up-to-date information."

    def get_condition_treatment(self, condition: str) -> str:
        """
        Find treatment options for a medical condition.
        
        Args:
            condition (str): Medical condition name
            
        Returns:
            str: Treatment information or error message
        """
        condition_norm = condition.strip().title()
        
        # Search for condition (case-insensitive)
        treatment_info = None
        for cond, treatments in self.condition_treatments.items():
            if cond.lower() == condition.lower():
                treatment_info = treatments
                break
        
        if not treatment_info:
            available_conditions = ', '.join(self.condition_treatments.keys())
            return f"No treatment information found for '{condition}'. Available conditions: {available_conditions}"
        
        # Format treatment information
        result = f"**Treatment Options for {condition_norm}:**\n\n"
        
        for category, treatments in treatment_info.items():
            category_formatted = category.replace('_', ' ').title()
            if isinstance(treatments, list):
                result += f"**{category_formatted}:** {', '.join(treatments)}\n"
            else:
                result += f"**{category_formatted}:** {treatments}\n"
        
        return result.strip()

    def get_dosage_guidelines(self, drug_name: str, patient_factors: Dict[str, Any]) -> str:
        """
        Provide dosage recommendations based on patient factors.
        
        Args:
            drug_name (str): Name of the drug
            patient_factors (dict): Patient characteristics (age, weight, kidney function, etc.)
            
        Returns:
            str: Dosage recommendations
        """
        drug_name_norm = drug_name.strip().title()
        
        # Get base drug information
        drug_info = None
        for generic, info in self.drug_data.items():
            if generic.lower() == drug_name.lower():
                drug_info = info
                break
        
        if not drug_info:
            return f"No dosage information found for '{drug_name}'"
        
        # Start with standard dosage
        base_dosage = drug_info.get('dosage', {})
        result = f"**Dosage Guidelines for {drug_name_norm}:**\n\n"
        
        # Add standard dosing
        result += "**Standard Dosing:**\n"
        result += self._format_dosage(base_dosage) + "\n\n"
        
        # Apply patient-specific adjustments
        adjustments = []
        
        # Age adjustments
        age = patient_factors.get('age')
        if age and age >= 65:
            adjustments.append("**Elderly Patient (≥65 years):** Start with lower doses and titrate slowly due to decreased kidney function and increased sensitivity.")
            if 'elderly' in base_dosage:
                adjustments.append(f"Recommended elderly dose: {base_dosage['elderly']}")
        
        # Weight considerations
        weight = patient_factors.get('weight_kg')
        if weight:
            if weight < 50:
                adjustments.append("**Low Body Weight (<50 kg):** Consider dose reduction to minimize side effects.")
            elif weight > 100:
                adjustments.append("**High Body Weight (>100 kg):** May require higher doses for efficacy, but monitor for side effects.")
        
        # Kidney function
        kidney_function = patient_factors.get('kidney_function', '').lower()
        if 'impaired' in kidney_function or 'reduced' in kidney_function:
            adjustments.append("**Kidney Impairment:** Dose reduction may be required. Monitor kidney function closely.")
        
        # Liver function
        liver_function = patient_factors.get('liver_function', '').lower()
        if 'impaired' in liver_function or 'reduced' in liver_function:
            adjustments.append("**Liver Impairment:** Dose reduction may be required for hepatically metabolized drugs.")
        
        # Add adjustments to result
        if adjustments:
            result += "**Patient-Specific Adjustments:**\n"
            result += '\n'.join(adjustments)
        else:
            result += "**Patient-Specific Adjustments:** No specific adjustments needed based on provided factors."
        
        result += "\n\n**Note:** Always consult current prescribing information and clinical guidelines for the most accurate dosing recommendations."
        
        return result

    def general_search(self, keyword: str) -> str:
        """
        Perform a general search across the pharmacy database.
        
        Args:
            keyword (str): Search keyword
            
        Returns:
            str: Search results
        """
        keyword_lower = keyword.lower()
        results = []
        
        # Search drug information
        for drug, info in self.drug_data.items():
            if keyword_lower in drug.lower():
                results.append(f"**Drug Match:** {drug} - {info.get('drug_class', 'Unknown class')}")
            
            # Search in drug details
            for field, value in info.items():
                if isinstance(value, str) and keyword_lower in value.lower():
                    results.append(f"**Drug Detail:** Found '{keyword}' in {drug} - {field}")
                elif isinstance(value, dict):
                    for subfield, subvalue in value.items():
                        if isinstance(subvalue, str) and keyword_lower in subvalue.lower():
                            results.append(f"**Drug Detail:** Found '{keyword}' in {drug} - {field}.{subfield}")
                        elif isinstance(subvalue, list):
                            for item in subvalue:
                                if isinstance(item, str) and keyword_lower in item.lower():
                                    results.append(f"**Drug Detail:** Found '{keyword}' in {drug} - {field}.{subfield}")
        
        # Search interactions
        for (drug1, drug2), interaction in self.interactions_data.items():
            if (keyword_lower in drug1.lower() or keyword_lower in drug2.lower() or
                any(keyword_lower in str(v).lower() for v in interaction.values())):
                results.append(f"**Interaction:** Found '{keyword}' in interaction between {drug1} and {drug2}")
        
        # Search conditions
        for condition, treatments in self.condition_treatments.items():
            if keyword_lower in condition.lower():
                results.append(f"**Condition:** {condition}")
            
            for treatment_type, treatment_list in treatments.items():
                if isinstance(treatment_list, list):
                    for treatment in treatment_list:
                        if keyword_lower in treatment.lower():
                            results.append(f"**Treatment:** Found '{keyword}' as treatment for {condition}")
                elif isinstance(treatment_list, str) and keyword_lower in treatment_list.lower():
                    results.append(f"**Treatment:** Found '{keyword}' in treatment info for {condition}")
        
        if results:
            # Remove duplicates and limit results
            unique_results = list(dict.fromkeys(results))[:10]
            return f"**Search Results for '{keyword}':**\n\n" + '\n'.join(unique_results)
        
        return f"No results found for '{keyword}' in the pharmacy database."

    def get_available_drugs(self) -> List[str]:
        """Return list of available drugs in the database."""
        return list(self.drug_data.keys())

    def get_available_conditions(self) -> List[str]:
        """Return list of available conditions in the database."""
        return list(self.condition_treatments.keys())

