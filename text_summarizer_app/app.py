from fastapi import FastAPI, Request
from pydantic import BaseModel
from transformers import T5ForConditionalGeneration, T5Tokenizer
import torch
import re
from fastapi.templating import Jinja2Templates #UI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles


# initialize our fastapi app
app=FastAPI(title="Text Summarizer App", description="Text Summarization using t5", version="1.0")

#model & tokenizer
model=T5ForConditionalGeneration.from_pretrained("./saved_summary_model")
tokenizer=T5Tokenizer.from_pretrained("./saved_summary_model")

#device
if torch.backends.mps.is_available():
    device=torch.device("mps")
elif torch.cuda.is_available():
    device=torch.device("cuda")
else:
    device=torch.device("cpu")

model.to(device)


#templating
templates=Jinja2Templates(directory=".")

#input schema for dialogue
class DialogueInput(BaseModel):
    dialogue:str #dialogue naam ki cheez exist krti h
    

def clean_data(text):
    text=re.sub(r"\r\n"," ",text)
    text=re.sub(r"\s+"," ",text)
    text=re.sub(r"<.*?>"," ",text)
    text=text.strip().lower()
    return text

def summarize_dialogue(dialogue : str)-> str:
    dialogue = clean_data(dialogue) #clean

    #tokenize
    inputs = tokenizer(
        dialogue,
        padding="max_length",
        max_length=512,
        truncation=True,
        return_tensors="pt" #pytorch tensors
        #tf => tensorflow 
    )
    #generate the summary => token ids
    model.to(device)
    targets=model.generate(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        max_length=150,
        num_beams=4, # 4 possible output sequence dega
        early_stopping=True
    )
    #token ids convert to summary => decoding
    summary=tokenizer.decode(targets[0],skip_special_tokens=True) #EOS, SEP
    return summary

#Api endpoints
@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={}
    )

@app.post("/summarize")
async def summarize(dialogue_input:DialogueInput):
    summary=summarize_dialogue(dialogue_input.dialogue)
    return {"summary":summary}