"""Writes stimuli.csv: 40 items, 8 speech acts x 5.

Within an item the scene, the listener and both candidate replies are identical.
Only what the speaker says changes: direct, indirect, or unrelated (control).
"""
import csv

# act, scene, direct, indirect, control, target reply, distractor reply
ITEMS = [
# request
("request","Maya and Jordan are reading in the living room beside an open window.","Please close the window.","It's getting really chilly in here.","I finished that book last week.","gets up and shuts it.","starts cooking some rice."),
("request","Maya and Jordan are studying while music plays from Jordan's speaker.","Please turn your music down.","I can barely hear myself think.","I had pasta for lunch.","lowers the volume.","waters the plants."),
("request","Maya is carrying three heavy boxes toward a closed door that Jordan is standing next to.","Please open the door for me.","I don't seem to have a free hand.","My cousin moved to Ohio.","pulls it open and steps aside.","sits down and checks the news."),
("request","Maya and Jordan are at the dinner table, and the salt is next to Jordan.","Please pass me the salt.","This soup could use a little something.","The meeting got moved to Tuesday.","slides the shaker across the table.","folds the laundry on the chair."),
("request","Maya is working at her desk while Jordan stands by the light switch in the dim room.","Please turn on the lights.","I can hardly see what I'm writing.","I might repaint the kitchen.","flips the switch.","feeds the cat."),
# refusal
("refusal","Jordan has just invited Maya to a party on Friday night.","No, I can't come to your party.","Friday is going to be pretty hectic for me.","I like the color of your jacket.","says, \"No worries, maybe next time.\"","says, \"Great, see you there!\""),
("refusal","Jordan has asked Maya to help move a couch this weekend.","No, I won't help you move it.","My back has been giving me trouble lately.","The bakery on Elm Street is new.","says, \"That's fine, I'll ask someone else.\"","says, \"Awesome, I'll pick you up at nine.\""),
("refusal","Jordan has offered Maya a second slice of cake.","No, I don't want any more.","I'm honestly so full from dinner.","It rained a lot this morning.","puts the rest of the cake away.","serves her a big piece."),
("refusal","Jordan has asked to borrow Maya's car for the afternoon.","No, you can't borrow my car.","The car has been acting strange and I'd hate for you to get stuck.","I watched a documentary about owls.","starts looking up the bus schedule.","grabs her keys and drives off."),
("refusal","Jordan has asked Maya to join the committee he runs.","No, I'm not going to join.","I've already got more on my plate than I can manage.","My phone case is cracked.","says, \"Understood, thanks for considering it.\"","says, \"Wonderful, welcome to the team!\""),
# negative feedback
("feedback","Maya has just read a report that Jordan wrote.","Your report has a lot of mistakes.","This might benefit from one more careful pass.","The cafeteria has new chairs.","sits back down to fix it.","submits it right away with pride."),
("feedback","Jordan has cooked a new recipe and asks Maya to taste it.","This tastes bad.","It's certainly an interesting combination of flavors.","The train was on time today.","looks disappointed and reconsiders the recipe.","beams and writes the recipe down to share."),
("feedback","Jordan has just rehearsed a presentation in front of Maya.","Your talk was boring and too long.","I think some people might start checking their phones halfway through.","My sister adopted a turtle.","begins cutting slides.","adds ten more slides."),
("feedback","Jordan shows Maya a logo he designed.","I don't like this design.","Have you thought about trying a few other directions?","The library closes at eight.","goes back to the drawing board.","sends it straight to the printer."),
("feedback","Jordan has been practicing a song and asks Maya how it sounded.","You were off key.","The high notes are a tricky part of that one, aren't they?","I need to renew my passport.","decides to practice that section again.","signs up to perform it tonight."),
# disagreement
("disagreement","Jordan proposes renting a large venue for the club event.","I disagree, that venue is too expensive.","Have we looked at what's left in the budget?","I got a haircut yesterday.","starts searching for cheaper places.","pays the deposit immediately."),
("disagreement","Jordan suggests driving through the night to reach the coast.","I disagree, driving all night is dangerous.","We'd both be pretty exhausted by three in the morning.","The printer is out of toner.","looks for a motel along the way.","starts the engine for the long haul."),
("disagreement","Jordan suggests launching the website tonight.","I disagree, it isn't ready yet.","There are still a few pages that error out when I click them.","My neighbor grows tomatoes.","agrees to delay the launch.","publishes the site at once."),
("disagreement","Jordan wants to get a puppy for their small apartment.","I disagree, we should not get a dog.","Who would be home to walk it during the day?","The museum has a new exhibit.","says, \"Fair point, maybe now isn't the time.\"","says, \"Great, let's pick one up today!\""),
("disagreement","Jordan says the team should skip testing to save time.","I disagree, we have to test it.","I still remember what happened the last time something went out unchecked.","I bought new running shoes.","schedules a round of testing.","ships the code without looking."),
# deadline
("deadline","Jordan still has to send Maya the final files, and it is Monday morning.","Send me the files by five today.","The client is expecting our package first thing tomorrow.","The elevator is fixed now.","gets to work so they go out this afternoon.","plans to deal with them next month."),
("deadline","Maya and Jordan are due to leave for the airport while Jordan is still packing.","Hurry up, we have to leave now.","The flight boards in under an hour.","That song has been stuck in my head.","zips the bag and heads for the door.","lies down for a long nap."),
("deadline","Jordan has not yet paid his share of the rent, which is due tomorrow.","Pay your rent share tonight.","The landlord is pretty strict about the first of the month.","I tried a new tea today.","opens his banking app to transfer the money.","books an expensive vacation."),
("deadline","Jordan borrowed Maya's textbook, and her exam is in two days.","Return my textbook by tonight.","I was hoping to do some studying before the exam.","The park added a fountain.","digs the book out of his bag and hands it over.","lends the book to another friend."),
("deadline","Jordan is writing an email while the shared office is about to lock for the night.","Finish up and get out in five minutes.","The building alarm sets itself at nine, and it's nearly that now.","My uncle collects stamps.","saves the draft and packs up.","settles in with a fresh pot of coffee."),
# correction
("correction","Jordan has just emailed a private document to the wrong person.","You sent the email to the wrong person.","I don't think that address belongs to who you think it does.","The gym has longer hours now.","quickly tries to recall the message.","relaxes, satisfied with a job done."),
("correction","Jordan tells guests the meeting is on Thursday, but it is on Wednesday.","You're wrong, it's on Wednesday.","Hmm, my calendar has it a day earlier.","I planted some basil.","checks the date and corrects himself.","repeats Thursday even more firmly."),
("correction","Jordan is pronouncing a colleague's name incorrectly while practicing an introduction.","You're saying her name wrong.","I've heard her say it a little differently.","Gas prices went down.","asks how it should sound.","keeps saying it the same way."),
("correction","Jordan has added up the bill and arrived at a total that is too high.","Your total is wrong.","Do you want to run those numbers once more?","The dog next door was barking.","adds the figures again.","pays the amount without a glance."),
("correction","Jordan is walking toward the north exit, but the car is parked by the south exit.","You're going the wrong way.","I could have sworn we parked on the other side.","I signed up for a pottery class.","turns around and heads back.","keeps walking straight ahead."),
# complaint
("complaint","Jordan is a waiter and Maya's meal has arrived cold.","My food is cold, please take it back.","I was expecting this to be a bit warmer.","I'm visiting from out of town.","takes the plate back to the kitchen.","brings over the dessert menu."),
("complaint","Jordan is Maya's roommate and has left dirty dishes in the sink for days.","Wash your dishes, this is disgusting.","We seem to be running low on clean plates.","I saw a rainbow earlier.","rolls up his sleeves and starts scrubbing.","adds another pan to the pile and leaves."),
("complaint","Jordan is a hotel clerk and Maya's room is next to a very loud party.","My room is too noisy, I want another one.","I'm not sure I'll get much sleep where I am.","The airport shuttle was blue.","offers to move her to a quieter floor.","hands her a map of local bars."),
("complaint","Jordan is Maya's neighbor and keeps parking across her driveway.","Stop parking across my driveway.","I've had a hard time getting my car out lately.","We are having a bake sale.","apologizes and moves his vehicle.","parks a second car right beside it."),
("complaint","Jordan manages a store where Maya bought a blender that stopped working.","This blender is broken and I want a refund.","It only ran once before it went completely silent.","My friend is learning French.","offers to give her money back.","tries to sell her a second warranty-free one."),
# leaving
("departure","It is late, and Maya is still chatting at Jordan's apartment.","I'm leaving now.","Wow, is it really that late already?","Your bookshelf is very tall.","walks her to the door.","brings out a board game to start."),
("departure","Jordan has been talking to Maya on the phone for an hour while her dinner burns.","I have to hang up now.","Something is starting to smell like smoke over here.","I updated my laptop.","says, \"Go, we'll talk later.\"","launches into another long story."),
("departure","Maya is at a networking event and Jordan has been talking to her for a long time.","I'm going to go now.","I shouldn't keep you from all the other people here.","The carpet here is green.","says goodbye and shakes her hand.","pulls up a chair for her."),
("departure","Jordan is hosting dinner, and Maya has an early shift tomorrow.","I need to go home now.","That alarm is going to come awfully early.","I used to play the flute.","fetches her coat.","pours her another full glass."),
("departure","Maya and Jordan are at a long meeting that has run over, and Maya has another appointment.","I'm leaving this meeting.","I'm afraid someone is waiting for me across town.","The coffee machine is new.","nods and wraps up so she can go.","opens a new item for discussion."),
]

with open("stimuli.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["item", "act", "scene", "direct", "indirect", "control", "target", "distractor"])
    for i, row in enumerate(ITEMS, 1):
        w.writerow([i, *row])
print(len(ITEMS), "items")
