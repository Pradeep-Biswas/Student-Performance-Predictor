
import sys


class CustomException(Exception):

    def __init__(self, error_message, error_detail):
        self.error_message = self.get_detailed_error_message(
            error_message,
            error_detail
        )
        super().__init__(self.error_message)

    def get_detailed_error_message(self, error_message, error_detail):

        _, _, exc_tb = error_detail.exc_info()

        if exc_tb is None:
            return str(error_message)

        file_name = exc_tb.tb_frame.f_code.co_filename

        error_message = (
            "Error occurred in the Python script [{0}]\n"
            "Line no: [{1}]\n"
            "Error message: [{2}]"
        ).format(
            file_name,
            exc_tb.tb_lineno,
            str(error_message)
        )

        return error_message

    def __str__(self):
        return self.error_message
