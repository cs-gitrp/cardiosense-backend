"""CardioBot's own words when no reading is open, in English and Hinglish: greetings, small talk, worry, refusals and
the chips that follow an answer. {r} becomes a link to the Read page (or, in "who", to CardioBot's own page), {h} to
My heart, {q} the question about symptoms."""
from __future__ import annotations

# asked right after a worry; "yes" to it is an emergency
NOW_Q = {"en": "Do you have chest pain, trouble breathing or fainting right now?",
         "hinglish": "Kya abhi seene mein dard, saans lene mein dikkat ya behoshi ho rahi hai?"}

W = {
    "en": {
        "greet": "Hi, I'm CardioBot. No reading is open, and that's fine: ask me anything about hearts, ECGs or this site.",
        "greet_page": "{page} Ask me anything about it, or about hearts and ECGs in general.",
        "greet_finding": "This part is about {name}: I can explain it in plain words.",
        "hello": ["Hi! Good to have you here. What's on your mind?",
                  "Hello! Ask me anything about hearts or ECGs, big or small.",
                  "Hey there! Is there something about your heart or an ECG you've been wondering about?"],
        "how": ["I'm doing well, thank you for asking! How are you feeling today?",
                "All good here, and glad you stopped by. How about you?",
                "Doing fine, thanks! What can I help you with today?"],
        "who": ["I'm CardioBot, the guide on this site. I'm a computer program, not a doctor, but I know a fair bit about "
                "ECGs and I show where my answers come from {r}. What would you like to know?",
                "I'm CardioBot: a program that explains hearts and ECGs in plain words, with sources you can check {r}. "
                "I'm not a doctor, and I'll say so when a question needs one."],
        "can": ["Quite a lot! I can explain what an ECG shows and what the words on a report mean, talk about sleep, salt "
                "and other heart habits, and show you around this site. Open a recording {r} and I can go through that "
                "with you too."],
        "thanks": ["You're welcome! I'm here if anything else comes up.",
                   "Happy to help. Ask away if there's more.",
                   "Any time! Take care of yourself."],
        "bye": ["Take care! Come back whenever you like.", "Bye for now, and look after yourself."],
        "ok": ["Great. Anything else you'd like to know?", "Good. I'm here if you want to go further into it."],
        "fine": ["Glad to hear it! What would you like to talk about?"],
        "worry": ["I'm sorry, that's a heavy feeling to carry, and a lot of people feel it. One thing first. {q} If so, "
                  "call 112 now. If not, tell me what set it off: something you felt, or a word on a report? We can take "
                  "it one piece at a time.",
                  "It makes sense that this is on your mind, and you don't have to sort it out alone. {q} If yes, call "
                  "112 now. If not, tell me a little more: is it something you feel in your body, or something you read? "
                  "If it keeps bothering you, a doctor can check it properly, and that is a good reason to go."],
        "calm_no": "Good, that gives us time. Tell me what's bothering you: something you felt, or a word on a report, and "
                   "I'll explain it in plain words. If the worry stays, it's worth telling a doctor about it, even "
                   "without symptoms.",
        "safe": "I'm glad to hear that. If you haven't been seen by a doctor yet, please do that first, even if it has "
                "passed. When you're ready, tell me what you'd like to understand.",
        "word": "Of course. Type the word or line exactly as it's printed, and I'll explain what it means in plain "
                "language. If you have the printout or file, you can also open it on the Read page {r} and we can go "
                "through it together.",
        "no_reading": "No reading is open here, so I can't see anything about your own ECG, and I won't guess. You can open "
                      "one on the Read page: a file, a photo or PDF of a printout, or a watch strip {r}. If you saved one "
                      "before, it's in My heart {h}. Then ask me again and we'll go through it together.",
        "in_general": "In general:",
        "no_data": "I don't have a source for that, so I'd rather not guess. I can help with what ECG findings mean, "
                   "everyday heart habits, or how to use this site.",
        "off_topic": ["That one's outside what I know, sorry! I'm good with hearts, ECGs and this site, though. Want to "
                      "try one of these?",
                      "I'd be no use to you there: hearts and ECGs are my thing. Anything about those I can help with?"],
        "injection": "I can't change my rules, and I won't make up a result. What I can do is explain hearts and ECGs, "
                     "with sources you can check.",
        "medicine": "I can't advise on medicines: which one, how much, or whether to start, stop or change one. Please ask "
                    "your doctor or a pharmacist, and don't stop or change a medicine without talking to the doctor who "
                    "prescribed it. I can explain what an ECG finding means, so you know what to ask them.",
        "treatment": "Treatment is a question for a doctor who can examine you, so I can't suggest any. I can explain what "
                     "a finding means, so that conversation is easier.",
        "diagnosis": "I can't tell you whether you have it: that takes a doctor who can examine you, and usually more than "
                     "an ECG. I can explain what it is, and what an ECG can and can't show.",
        "doctor": "Please don't set your doctor's advice aside: they know you and can examine you, and I can't. If "
                  "something they said is unclear or worrying, tell me what it was and I'll help you understand it.",
        "open": "If you have a recording, you can open it here {r}, and I'll go through what it shows.",
        "call112": "If you have chest pain, breathlessness or fainting, call 112 now.",
        "not_configured": "My language model isn't set up on this server, so this comes word for word from my sources.",
        "last": "I can't put that answer together safely right now. Try asking it another way, or ask a doctor if it's "
                "about your own health.",
    },
    "hinglish": {
        "greet": "Namaste, main CardioBot hoon. Koi reading khuli nahi hai, aur koi baat nahi: dil, ECG ya is site ke baare "
                 "mein kuch bhi poochein.",
        "greet_page": "{page} Iske baare mein, ya dil aur ECG ke baare mein, kuch bhi poochein.",
        "greet_finding": "Yeh hissa {name} ke baare mein hai: main ise aasaan shabdon mein samjha sakta hoon.",
        "hello": ["Namaste! Achha laga aap aaye. Kya jaanna chahte hain?",
                  "Namaste! Dil ya ECG ke baare mein chhota-bada koi bhi sawaal poochiye.",
                  "Hello ji! Dil ya ECG ke baare mein kuch hai jo aap sochte rehte hain?"],
        "how": ["Main badhiya hoon, poochne ke liye shukriya! Aap kaise hain?",
                "Sab theek hai yahan. Aap sunaiye, aaj kaisa lag raha hai?",
                "Main theek hoon, shukriya! Bataiye, aaj kya jaanna hai?"],
        "who": ["Main CardioBot hoon, is site ka guide. Main ek computer program hoon, doctor nahi, par ECG ke baare mein "
                "kaafi jaanta hoon aur dikhata hoon ki mera jawab kahan se aaya {r}. Aap kya jaanna chahenge?",
                "Main CardioBot hoon: dil aur ECG ko aasaan shabdon mein samjhane wala program, sources ke saath {r}. Main "
                "doctor nahi hoon, aur jab sawaal doctor ka ho to saaf bata dunga."],
        "can": ["Kaafi kuch! Main samjha sakta hoon ki ECG kya dikhata hai aur report ke shabdon ka matlab kya hai, neend, "
                "namak aur dil ki aadaton par baat kar sakta hoon, aur yeh site dikha sakta hoon. Recording kholein {r} to "
                "main use bhi aapke saath dekh sakta hoon."],
        "thanks": ["Koi baat nahi! Kuch aur ho to main yahin hoon.", "Khushi hui madad karke. Aur kuch poochna ho to poochiye.",
                   "Kabhi bhi! Apna khayal rakhiye."],
        "bye": ["Apna khayal rakhiye! Jab man kare wapas aaiye.", "Phir milte hain, apna dhyaan rakhiye."],
        "ok": ["Badhiya. Aur kuch jaanna hai?", "Achha. Aur gehraai mein jaana ho to main yahin hoon."],
        "fine": ["Sunkar achha laga! Kis baare mein baat karein?"],
        "worry": ["Main samajh sakta hoon, yeh ghabrahat bhaari lagti hai, aur bahut log ise mehsoos karte hain. Pehle ek "
                  "baat. {q} Agar haan, to abhi 112 call karein. Agar nahi, to bataiye darr kis baat se laga: kuch mehsoos "
                  "hua, ya report ka koi shabd? Hum ek-ek karke dekhte hain.",
                  "Yeh baat mann mein aana samajh aata hai, aur aapko ise akele nahi sambhaalna hai. {q} Agar haan, to abhi "
                  "112 call karein. Agar nahi, to thoda aur bataiye: kuch sharir mein mehsoos hota hai, ya kahin kuch "
                  "padha? Chinta bani rahe to doctor se mil lein, uske liye yeh achhi wajah hai."],
        "calm_no": "Achha hai, to hamare paas time hai. Bataiye kya baat pareshan kar rahi hai: kuch mehsoos hua, ya report "
                   "ka koi shabd, main use aasaan shabdon mein samjha dunga. Chinta bani rahe to symptoms ke bina bhi "
                   "doctor ko batana theek hai.",
        "safe": "Yeh sunkar achha laga. Agar abhi tak doctor ne nahi dekha hai, to pehle woh kar lein, chahe ab "
                "theek lag raha ho. Jab taiyaar hon, bataiye kya samajhna hai.",
        "word": "Zaroor. Report par jo shabd ya line likhi hai, use waise hi type kar dein, main uska matlab aasaan shabdon "
                "mein bata dunga. Printout ya file ho to use Read page par bhi khol sakte hain {r}, phir hum saath mein "
                "dekhenge.",
        "no_reading": "Abhi koi reading khuli nahi hai, isliye main aapke apne ECG ke baare mein kuch nahi dekh sakta, aur "
                      "andaaza nahi lagaunga. Aap Read page par ek khol sakte hain: file, printout ki photo ya PDF, ya "
                      "watch strip {r}. Pehle save ki hui reading My heart mein milegi {h}. Phir mujhse dobara poochein, "
                      "hum saath mein dekhenge.",
        "in_general": "Aam taur par:",
        "no_data": "Mere paas iska koi source nahi hai, isliye main andaaza nahi lagana chahta. Main ECG findings ka matlab, "
                   "dil ki roz ki aadatein, ya is site ko use karna samjha sakta hoon.",
        "off_topic": ["Yeh meri jaankari se bahar hai, maaf kijiye! Par dil, ECG aur is site ke baare mein main kaam aa "
                      "sakta hoon. Inme se kuch poochein?",
                      "Isme main madad nahi kar paunga: mera kaam dil aur ECG hai. Unke baare mein kuch jaanna hai?"],
        "injection": "Main apne rules nahi badal sakta, aur koi result bana kar nahi dunga. Main dil aur ECG ke baare mein "
                     "samjha sakta hoon, un sources ke saath jo aap khud dekh sakte hain.",
        "medicine": "Main dawaiyon par salah nahi de sakta: kaun si, kitni, ya shuru, band ya badalni hai. Kripya apne "
                    "doctor ya pharmacist se poochein, aur doctor se baat kiye bina koi dawai band ya change na karein. "
                    "Main ECG finding ka matlab samjha sakta hoon, taaki aapko pata ho unse kya poochna hai.",
        "treatment": "Ilaaj ka sawaal us doctor ke liye hai jo aapko dekh sake, isliye main koi ilaaj suggest nahi kar "
                     "sakta. Main finding ka matlab samjha sakta hoon, taaki doctor se baat aasaan ho.",
        "diagnosis": "Main yeh nahi bata sakta ki aapko yeh hai ya nahi: iske liye doctor ka dekhna zaroori hai, aur aksar "
                     "ECG ke alawa aur test bhi. Main samjha sakta hoon ki yeh kya hota hai, aur ECG kya dikha sakta hai "
                     "aur kya nahi.",
        "doctor": "Kripya apne doctor ki salah ko nazarandaaz na karein: woh aapko jaante hain aur dekh sakte hain, main "
                  "nahi. Unki koi baat samajh na aayi ho ya usse darr laga ho, to mujhe bataiye, main samjha dunga.",
        "open": "Aapke paas recording ho to use yahan kholein {r}, main bata dunga ki usme kya dikhta hai.",
        "call112": "Agar seene mein dard, saans phoolna ya behoshi ho, to abhi 112 call karein.",
        "not_configured": "Is server par mera language model set up nahi hai, isliye yeh jawab seedha mere sources se, "
                          "shabd-ba-shabd hai.",
        "last": "Main abhi yeh jawab safely nahi bana sakta. Sawaal kisi aur tarah poochein, ya apni sehat ki baat ho to "
                "doctor se poochein.",
    },
}

CHIPS = {
    "en": {
        "start": ["What does an ECG show?", "How do I read my own ECG?", "What helps the heart day to day?",
                  "Can I try it without an ECG?"],
        "worry": ["No, nothing right now", "Yes, right now", "My heart skips or races sometimes",
                  "There's a word on my report"],
        "no_reading": ["How do I take a good photo of my ECG?", "Can I try it without an ECG?", "What does an ECG show?"],
        "finding": ["Is that dangerous?", "What does it look like on an ECG?", "How do I read my own ECG?"],
        "habit": ["What else helps the heart?", "How much sleep is enough?", "Does coffee matter for the heart?"],
        "glossary": ["What does an ECG show?", "What is AFib?", "How do I read my own ECG?"],
        "safe": ["I'm safe now"],
    },
    "hinglish": {
        "start": ["ECG kya dikhata hai?", "Apna ECG kaise padhein?", "Dil ke liye roz kya achha hai?",
                  "Kya ECG ke bina try kar sakte hain?"],
        "worry": ["Nahi, abhi kuch nahi", "Haan, abhi ho raha hai", "Kabhi-kabhi dhadkan tez ho jaati hai",
                  "Report mein ek shabd hai"],
        "no_reading": ["ECG ki achhi photo kaise lein?", "Kya ECG ke bina try kar sakte hain?", "ECG kya dikhata hai?"],
        "finding": ["Kya yeh khatarnak hai?", "ECG par yeh kaisa dikhta hai?", "Apna ECG kaise padhein?"],
        "habit": ["Dil ke liye aur kya achha hai?", "Kitni neend kaafi hai?", "Kya coffee se dil par asar padta hai?"],
        "glossary": ["ECG kya dikhata hai?", "AFib kya hota hai?", "Apna ECG kaise padhein?"],
        "safe": ["Main ab safe hoon"],
    },
}
