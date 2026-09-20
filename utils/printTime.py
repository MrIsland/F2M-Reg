import datetime

def printCurrentDatetime():
    current_datetime = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S: ')
    return current_datetime

def getCurrentDatetime():
    current_datetime = datetime.datetime.now().strftime('%Y-%m-%d_%H:%M:%S')
    return str(current_datetime)

def getCurrentDatetime_f():
    current_datetime = datetime.datetime.now().strftime('%Y-%m-%d_%H:%M:%S.%f')
    return str(current_datetime)
