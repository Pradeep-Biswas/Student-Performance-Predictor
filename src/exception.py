import sys

class customexception(Exception):
    
    def __init__(self,error_message,error_detail):
        super().__init__(error_message)
        
        self.error_message = self.get_detailed_error_message(
            error_message,
            error_detail
        )
        
    def get_detailed_error_message(self,error_message,error_detail):
        _, _, exc_tb = error_detail.exc_info()
        
        file_name = exc_tb.tb_frame.f_code.co_filename
        
        error_message = (
            "Error occured in the python script [{0}]",
            "Line no: [{1}]",
            "error_message: [{2}]"
        ).format(
            file_name,
            exc_tb.lineno,
            str(error_message)
        )
        
        return error_message
    def __str__(self):
        return self.error_message